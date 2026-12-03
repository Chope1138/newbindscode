// Compile on Raspberry Pi OS:
//   g++ -std=c++17 -O2 -Wall -Wextra window_shade_ui.cpp -o window_shade_ui $(pkg-config --cflags --libs opencv4 gtk+-3.0) -lpthread
// Run:
//   ./window_shade_ui

#include <errno.h>
#include <fcntl.h>
#include <gtk/gtk.h>
#include <linux/gpio.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// 1. Hardware Constants (Matches your window_shade_camera.cpp)
// ============================================================================
const char GPIO_CHIP[] = "/dev/gpiochip0";
const int MOTOR_COUNT = 4;
const int PINS_PER_MOTOR = 4;
const int PHASE_COUNT = 8;
const int STEP_DELAY_MS = 5;
const int CAMERA_INDEX = 0;

// 1024 half-steps = 90 deg -> 4096 half-steps = 1 motor revolution.
// 3 motor revolutions = 1 full fin rotation (360 deg) = 12288 half-steps.
const int HALF_STEPS_PER_MOTOR_REV = 4096;
const int MOTOR_REVS_PER_FIN_REV = 3;
const int HALF_STEPS_PER_FIN_REV = HALF_STEPS_PER_MOTOR_REV * MOTOR_REVS_PER_FIN_REV;  // 12288

const unsigned MOTOR_PINS[MOTOR_COUNT][PINS_PER_MOTOR] = {
    {14, 15,  4,  5},  // Motor 1 (Top-Left)
    {18, 17, 27, 22},  // Motor 2 (Top-Right)
    {23, 24, 10, 25},  // Motor 3 (Bottom-Left)
    { 9,  8, 11,  7},  // Motor 4 (Bottom-Right)
};

const int PHASES[PHASE_COUNT][PINS_PER_MOTOR] = {
    {1, 0, 0, 0},
    {1, 1, 0, 0},
    {0, 1, 0, 0},
    {0, 1, 1, 0},
    {0, 0, 1, 0},
    {0, 0, 1, 1},
    {0, 0, 0, 1},
    {1, 0, 0, 1},
};

const int ALL_LOW[PINS_PER_MOTOR] = {0, 0, 0, 0};
const char* PRESET_FILE = "presets.cfg";

// ============================================================================
// 2. Shared State & Motor Control
// ============================================================================
struct Motor {
    int lineFd = -1;
    int phase = 0;
    bool holding = false;
    std::atomic<long> positionSteps{0};
    std::atomic<int> jogDirection{0};     // -1 = CCW, 0 = Stop, +1 = CW
    std::atomic<long> targetSteps{0};     // Used for presets & auto moves
    std::atomic<bool> hasTarget{false};
};

Motor motors[MOTOR_COUNT];
std::mutex gpioMutex[MOTOR_COUNT];
std::atomic<bool> appRunning{true};

// Auto Camera Configuration (Updated by UI sliders/switches)
struct AutoConfig {
    std::atomic<bool> enabled{false};
    std::atomic<bool> clockwise{true};
    std::atomic<int> lowThreshold{100};
    std::atomic<int> highThreshold{150};
    std::atomic<int> moveDegrees{90};     // Fin degrees (15 to 360)
    std::atomic<int> boxSizePercent{25};  // Corner box size (% of width/height)
};

AutoConfig autoCfg;
int lastCornerBand[MOTOR_COUNT] = {0, 0, 0, 0};

// Presets storage (3 presets x 4 motors)
long presets[3][MOTOR_COUNT] = {
    {0, 0, 0, 0},
    {HALF_STEPS_PER_FIN_REV / 4, HALF_STEPS_PER_FIN_REV / 4, HALF_STEPS_PER_FIN_REV / 4, HALF_STEPS_PER_FIN_REV / 4},
    {HALF_STEPS_PER_FIN_REV / 2, HALF_STEPS_PER_FIN_REV / 2, HALF_STEPS_PER_FIN_REV / 2, HALF_STEPS_PER_FIN_REV / 2}
};

// Shared camera frame for GTK display
std::mutex frameMutex;
cv::Mat latestDisplayFrame;
std::atomic<bool> newFrameAvailable{false};

// ============================================================================
// 3. Low-Level Linux GPIO Functions
// ============================================================================
int requestGpioOutput(int chipFd, const unsigned pins[], int pinCount) {
    gpio_v2_line_request request = {};
    request.num_lines = pinCount;
    snprintf(request.consumer, sizeof(request.consumer), "window-shade-ui");
    for (int i = 0; i < pinCount; i++) {
        request.offsets[i] = pins[i];
    }
    request.config.flags = GPIO_V2_LINE_FLAG_OUTPUT;
    request.config.num_attrs = 1;
    request.config.attrs[0].attr.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES;
    request.config.attrs[0].attr.values = 0;
    request.config.attrs[0].mask = 0b1111;

    if (ioctl(chipFd, GPIO_V2_GET_LINE_IOCTL, &request) < 0) {
        perror("Requesting GPIO lines");
        return -1;
    }
    return request.fd;
}

bool writeMotorPins(int idx, const int levels[]) {
    if (motors[idx].lineFd < 0) return false;
    gpio_v2_line_values values = {};
    values.mask = 0b1111;
    for (int pin = 0; pin < PINS_PER_MOTOR; pin++) {
        if (levels[pin] == 1) values.bits |= 1U << pin;
    }
    return ioctl(motors[idx].lineFd, GPIO_V2_LINE_SET_VALUES_IOCTL, &values) >= 0;
}

void releaseMotorCoil(int idx) {
    std::lock_guard<std::mutex> lock(gpioMutex[idx]);
    if (motors[idx].holding) {
        writeMotorPins(idx, ALL_LOW);
        motors[idx].holding = false;
    }
}

void stepMotorOnce(int idx, int dir) {
    std::lock_guard<std::mutex> lock(gpioMutex[idx]);
    if (motors[idx].lineFd < 0) return;

    if (!motors[idx].holding) {
        writeMotorPins(idx, PHASES[motors[idx].phase]);
        motors[idx].holding = true;
        usleep(STEP_DELAY_MS * 1000);
    }

    if (dir > 0) {
        motors[idx].phase = (motors[idx].phase + 1) % PHASE_COUNT;
        motors[idx].positionSteps++;
    } else {
        motors[idx].phase = (motors[idx].phase - 1 + PHASE_COUNT) % PHASE_COUNT;
        motors[idx].positionSteps--;
    }

    writeMotorPins(idx, PHASES[motors[idx].phase]);
}

bool setupHardware() {
    int chipFd = open(GPIO_CHIP, O_RDONLY | O_CLOEXEC);
    if (chipFd < 0) {
        perror("Opening /dev/gpiochip0 (running in UI-only simulation mode)");
        return false;
    }
    for (int i = 0; i < MOTOR_COUNT; i++) {
        motors[i].lineFd = requestGpioOutput(chipFd, MOTOR_PINS[i], PINS_PER_MOTOR);
    }
    close(chipFd);
    return true;
}

void shutdownHardware() {
    for (int i = 0; i < MOTOR_COUNT; i++) {
        releaseMotorCoil(i);
        if (motors[i].lineFd >= 0) {
            close(motors[i].lineFd);
            motors[i].lineFd = -1;
        }
    }
}

// ============================================================================
// 4. Dedicated Motor Worker Threads (Smooth Non-Blocking Stepping)
// ============================================================================
void motorWorkerThread(int idx) {
    while (appRunning) {
        int jog = motors[idx].jogDirection.load();
        if (jog != 0) {
            // Manual hold-to-turn overrides target moves
            motors[idx].hasTarget = false;
            stepMotorOnce(idx, jog);
            usleep(STEP_DELAY_MS * 1000);
        } else if (motors[idx].hasTarget.load()) {
            long current = motors[idx].positionSteps.load();
            long target = motors[idx].targetSteps.load();
            if (current < target) {
                stepMotorOnce(idx, 1);
                usleep(STEP_DELAY_MS * 1000);
            } else if (current > target) {
                stepMotorOnce(idx, -1);
                usleep(STEP_DELAY_MS * 1000);
            } else {
                motors[idx].hasTarget = false;
                releaseMotorCoil(idx);
            }
        } else {
            releaseMotorCoil(idx);
            usleep(15000);  // 15ms idle sleep
        }
    }
    releaseMotorCoil(idx);
}

// ============================================================================
// 5. Camera Thread (4-Corner Brightness Detection & Overlay)
// ============================================================================
void cameraWorkerThread() {
    cv::VideoCapture camera(CAMERA_INDEX);
    if (!camera.isOpened()) {
        fprintf(stderr, "Warning: Could not open camera %d.\n", CAMERA_INDEX);
    }

    const char* cornerLabels[4] = {"M1 (TL)", "M2 (TR)", "M3 (BL)", "M4 (BR)"};

    while (appRunning) {
        cv::Mat frame;
        if (!camera.isOpened() || !camera.read(frame) || frame.empty()) {
            // Generate placeholder image if camera is unplugged
            frame = cv::Mat(360, 480, CV_8UC3, cv::Scalar(35, 35, 40));
            cv::putText(frame, "Camera Index 0 Not Found", cv::Point(70, 180),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(100, 100, 255), 2);
            std::lock_guard<std::mutex> lock(frameMutex);
            latestDisplayFrame = frame.clone();
            newFrameAvailable = true;
            usleep(200000);
            continue;
        }

        int w = frame.cols;
        int h = frame.rows;
        double pct = autoCfg.boxSizePercent.load() / 100.0;
        int bw = static_cast<int>(w * pct);
        int bh = static_cast<int>(h * pct);

        // 4 Corner ROIs: 0=Top-Left (M1), 1=Top-Right (M2), 2=Bottom-Left (M3), 3=Bottom-Right (M4)
        cv::Rect corners[4] = {
            cv::Rect(0, 0, bw, bh),
            cv::Rect(w - bw, 0, bw, bh),
            cv::Rect(0, h - bh, bw, bh),
            cv::Rect(w - bw, h - bh, bw, bh)
        };

        int lowThresh = autoCfg.lowThreshold.load();
        int highThresh = autoCfg.highThreshold.load();
        bool isAuto = autoCfg.enabled.load();
        int dir = autoCfg.clockwise.load() ? 1 : -1;
        long stepsToMove = static_cast<long>((autoCfg.moveDegrees.load() / 360.0) * HALF_STEPS_PER_FIN_REV);

        for (int i = 0; i < 4; i++) {
            cv::Mat grayRoi;
            cv::cvtColor(frame(corners[i]), grayRoi, cv::COLOR_BGR2GRAY);
            double brightness = cv::mean(grayRoi)[0];

            int currentBand = 0;
            cv::Scalar boxColor(0, 220, 220);  // Yellow = middle hysteresis band

            if (brightness <= lowThresh) {
                currentBand = 1;
                boxColor = cv::Scalar(255, 140, 50);  // Blue-ish = Dark
            } else if (brightness >= highThresh) {
                currentBand = 3;
                boxColor = cv::Scalar(50, 230, 80);   // Green = Bright
            }

            if (isAuto && currentBand != 0) {
                if (lastCornerBand[i] != 0 && currentBand != lastCornerBand[i]) {
                    // Trigger motor movement if idle
                    if (!motors[i].hasTarget.load() && motors[i].jogDirection.load() == 0) {
                        motors[i].targetSteps = motors[i].positionSteps.load() + (dir * stepsToMove);
                        motors[i].hasTarget = true;
                    }
                }
                lastCornerBand[i] = currentBand;
            } else if (!isAuto) {
                lastCornerBand[i] = currentBand;
            }
            // Draw box and brightness readout on video preview
            cv::rectangle(frame, corners[i], boxColor, 2);
            char label[64];
            snprintf(label, sizeof(label), "%s: %.0f", cornerLabels[i], brightness);
            int textY = (i < 2) ? (bh - 8) : (h - bh + 20);
            int textX = (i % 2 == 0) ? 6 : (w - bw + 6);
            cv::putText(frame, label, cv::Point(textX, textY),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, boxColor, 2);
        }
        // Convert BGR to RGB for GTK Pixbuf
        cv::Mat rgbFrame;
        cv::cvtColor(frame, rgbFrame, cv::COLOR_BGR2RGB);
        {
            std::lock_guard<std::mutex> lock(frameMutex);
            latestDisplayFrame = rgbFrame;
            newFrameAvailable = true;
        }
        usleep(80000);  // ~12 FPS UI preview
    }
}
// ============================================================================
// 6. Preset File Persistence
// ============================================================================
void savePresetsToDisk() {
    std::ofstream out(PRESET_FILE);
    if (!out) return;
    for (int p = 0; p < 3; p++) {
        out << presets[p][0] << " " << presets[p][1] << " "
            << presets[p][2] << " " << presets[p][3] << "\n";
    }
}
void loadPresetsFromDisk() {
    std::ifstream in(PRESET_FILE);
    if (!in) return;
    for (int p = 0; p < 3; p++) {
        in >> presets[p][0] >> presets[p][1] >> presets[p][2] >> presets[p][3];
    }
}
// ============================================================================
// 7. GTK3 Touch UI Callbacks & Widgets
// ============================================================================
GtkWidget* motorPosLabels[MOTOR_COUNT];
GtkWidget* cameraImageWidget = nullptr;
GtkWidget* statusLabel = nullptr;
// Hold-to-rotate button press/release handlers
struct JogData {
    int motorIdx;
    int direction;
};
gboolean onJogPress(GtkWidget*, GdkEventButton*, gpointer userData) {
    auto* data = static_cast<JogData*>(userData);
    autoCfg.enabled = false;  // Safety: pause auto mode during manual override
    motors[data->motorIdx].jogDirection = data->direction;
    return FALSE;
}
gboolean onJogRelease(GtkWidget*, GdkEventButton*, gpointer userData) {
    auto* data = static_cast<JogData*>(userData);
    motors[data->motorIdx].jogDirection = 0;
    return FALSE;
}
void onZeroMotorClicked(GtkWidget*, gpointer userData) {
    int idx = GPOINTER_TO_INT(userData);
    motors[idx].hasTarget = false;
    motors[idx].positionSteps = 0;
}
void onApplyPresetClicked(GtkWidget*, gpointer userData) {
    int p = GPOINTER_TO_INT(userData);
    autoCfg.enabled = false;
    for (int i = 0; i < MOTOR_COUNT; i++) {
        motors[i].targetSteps = presets[p][i];
        motors[i].hasTarget = true;
    }
    char msg[64];
    snprintf(msg, sizeof(msg), "Moving to Preset %d...", p + 1);
    gtk_label_set_text(GTK_LABEL(statusLabel), msg);
}
void onSavePresetClicked(GtkWidget*, gpointer userData) {
    int p = GPOINTER_TO_INT(userData);
    for (int i = 0; i < MOTOR_COUNT; i++) {
        presets[p][i] = motors[i].positionSteps.load();
    }
    savePresetsToDisk();
    char msg[64];
    snprintf(msg, sizeof(msg), "Saved current positions to Preset %d!", p + 1);
    gtk_label_set_text(GTK_LABEL(statusLabel), msg);
}
gboolean onAutoSwitchToggled(GtkSwitch* sw, gboolean state, gpointer) {
    autoCfg.enabled = state;
    gtk_switch_set_state(sw, state);
    gtk_label_set_text(GTK_LABEL(statusLabel),
                       state ? "Auto Camera Mode: ACTIVE" : "Auto Camera Mode: OFF (Manual)");
    return TRUE;  // We already set the switch state ourselves
}
gboolean onDirectionSwitchToggled(GtkSwitch* sw, gboolean state, gpointer) {
    autoCfg.clockwise = state;
    gtk_switch_set_state(sw, state);
    return TRUE;  // We already set the switch state ourselves
}
void onDegreesSliderChanged(GtkRange* range, gpointer) {
    autoCfg.moveDegrees = static_cast<int>(gtk_range_get_value(range));
}
void onLowThreshChanged(GtkRange* range, gpointer) {
    autoCfg.lowThreshold = static_cast<int>(gtk_range_get_value(range));
}
void onHighThreshChanged(GtkRange* range, gpointer) {
    autoCfg.highThreshold = static_cast<int>(gtk_range_get_value(range));
}
void onBoxSizeChanged(GtkRange* range, gpointer) {
    autoCfg.boxSizePercent = static_cast<int>(gtk_range_get_value(range));
}
// Periodic UI refresh timer (updates angles & camera preview)
gboolean onUiRefreshTimer(gpointer) {
    for (int i = 0; i < MOTOR_COUNT; i++) {
        long steps = motors[i].positionSteps.load();
        double finDegrees = (static_cast<double>(steps) / HALF_STEPS_PER_FIN_REV) * 360.0;
        double motorRevs = static_cast<double>(steps) / HALF_STEPS_PER_MOTOR_REV;
        char buf[96];
        snprintf(buf, sizeof(buf), "Fin: %.1f°  (%.2f motor revs | %ld steps)",
                 finDegrees, motorRevs, steps);
        gtk_label_set_text(GTK_LABEL(motorPosLabels[i]), buf);
    }
    if (newFrameAvailable.exchange(false) && cameraImageWidget != nullptr) {
        cv::Mat frameCopy;
        {
            std::lock_guard<std::mutex> lock(frameMutex);
            if (!latestDisplayFrame.empty()) {
                cv::resize(latestDisplayFrame, frameCopy, cv::Size(400, 300));
            }
        }
        if (!frameCopy.empty()) {
            GdkPixbuf* wrapper = gdk_pixbuf_new_from_data(
                frameCopy.data, GDK_COLORSPACE_RGB, FALSE, 8,
                frameCopy.cols, frameCopy.rows, frameCopy.step, nullptr, nullptr);
            GdkPixbuf* pixbuf = gdk_pixbuf_copy(wrapper);  // Own copy, frameCopy is temporary
            g_object_unref(wrapper);
            gtk_image_set_from_pixbuf(GTK_IMAGE(cameraImageWidget), pixbuf);
            g_object_unref(pixbuf);
        }
    }
    return G_SOURCE_CONTINUE;
}
void applyTouchCss() {
    GtkCssProvider* provider = gtk_css_provider_new();
    const char* css =
        "window { background-color: #1e2229; color: #f0f4f8; }"
        "notebook tab { padding: 10px 20px; font-size: 16px; font-weight: bold; }"
        "frame { border: 1px solid #3b4252; border-radius: 8px; padding: 6px; background-color: #282c34; }"
        "button { font-size: 15px; font-weight: bold; border-radius: 8px; padding: 10px; }"
        "button.jog-btn { background: #3b82f6; color: white; min-height: 58px; }"
        "button.jog-btn:active { background: #1d4ed8; }"
        "button.preset-btn { background: #10b981; color: white; min-height: 44px; }"
        "button.save-btn { background: #4b5563; color: white; min-height: 44px; }"
        "label.motor-title { font-size: 16px; font-weight: bold; color: #93c5fd; }"
        "label.pos-text { font-size: 13px; color: #cbd5e1; }";
    gtk_css_provider_load_from_data(provider, css, -1, nullptr);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(), GTK_STYLE_PROVIDER(provider),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(provider);
}
int main(int argc, char* argv[]) {
    gtk_init(&argc, &argv);
    applyTouchCss();
    loadPresetsFromDisk();
    setupHardware();
    // Launch 4 motor worker threads + 1 camera thread
    std::vector<std::thread> workers;
    for (int i = 0; i < MOTOR_COUNT; i++) {
        workers.emplace_back(motorWorkerThread, i);
    }
    std::thread camThread(cameraWorkerThread);
    // Main Window sized for Raspberry Pi 7-inch Touchscreen (800x480)
    GtkWidget* window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "Smart Window Blinds Controller");
    gtk_window_set_default_size(GTK_WINDOW(window), 800, 480);
    g_signal_connect(window, "destroy", G_CALLBACK(+[](GtkWidget*, gpointer) {
                         appRunning = false;
                         gtk_main_quit();
                     }),
                     nullptr);
    GtkWidget* rootBox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_container_set_border_width(GTK_CONTAINER(rootBox), 8);
    gtk_container_add(GTK_CONTAINER(window), rootBox);
    // Top Status & Master Auto Mode Bar
    GtkWidget* topBar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12);
    statusLabel = gtk_label_new("Ready (Manual Mode)");
    gtk_widget_set_halign(statusLabel, GTK_ALIGN_START);
    gtk_box_pack_start(GTK_BOX(topBar), statusLabel, TRUE, TRUE, 4);
    GtkWidget* autoLbl = gtk_label_new("Auto Camera Mode:");
    GtkWidget* autoSwitch = gtk_switch_new();
    g_signal_connect(autoSwitch, "state-set", G_CALLBACK(onAutoSwitchToggled), nullptr);
    gtk_box_pack_end(GTK_BOX(topBar), autoSwitch, FALSE, FALSE, 4);
    gtk_box_pack_end(GTK_BOX(topBar), autoLbl, FALSE, FALSE, 4);
    gtk_box_pack_start(GTK_BOX(rootBox), topBar, FALSE, FALSE, 2);
    // Notebook Tabs: Tab 1 = Manual & Presets, Tab 2 = Camera & Auto Settings
    GtkWidget* notebook = gtk_notebook_new();
    gtk_box_pack_start(GTK_BOX(rootBox), notebook, TRUE, TRUE, 0);
    // ------------------------------------------------------------------------
    // TAB 1: Individual Motor Hold-to-Turn Controls + Presets
    // ------------------------------------------------------------------------
    GtkWidget* manualPage = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_container_set_border_width(GTK_CONTAINER(manualPage), 6);
    GtkWidget* motorGrid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(motorGrid), 8);
    gtk_grid_set_column_spacing(GTK_GRID(motorGrid), 8);
    gtk_grid_set_row_homogeneous(GTK_GRID(motorGrid), TRUE);
    gtk_grid_set_column_homogeneous(GTK_GRID(motorGrid), TRUE);
    const char* motorNames[4] = {
        "Motor 1 (Top-Left)", "Motor 2 (Top-Right)",
        "Motor 3 (Bottom-Left)", "Motor 4 (Bottom-Right)"};
    for (int i = 0; i < MOTOR_COUNT; i++) {
        GtkWidget* frame = gtk_frame_new(nullptr);
        GtkWidget* cardBox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
        gtk_container_add(GTK_CONTAINER(frame), cardBox);
        // Header row: Title + Zero button
        GtkWidget* headerBox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
        GtkWidget* title = gtk_label_new(motorNames[i]);
        gtk_style_context_add_class(gtk_widget_get_style_context(title), "motor-title");
        GtkWidget* zeroBtn = gtk_button_new_with_label("Set 0°");
        g_signal_connect(zeroBtn, "clicked", G_CALLBACK(onZeroMotorClicked), GINT_TO_POINTER(i));
        gtk_box_pack_start(GTK_BOX(headerBox), title, TRUE, TRUE, 2);
        gtk_box_pack_end(GTK_BOX(headerBox), zeroBtn, FALSE, FALSE, 2);
        gtk_box_pack_start(GTK_BOX(cardBox), headerBox, FALSE, FALSE, 0);
        // Position readout
        motorPosLabels[i] = gtk_label_new("Fin: 0.0° (0.00 motor revs | 0 steps)");
        gtk_style_context_add_class(gtk_widget_get_style_context(motorPosLabels[i]), "pos-text");
        gtk_box_pack_start(GTK_BOX(cardBox), motorPosLabels[i], FALSE, FALSE, 0);
        // Hold-to-Turn Buttons (CCW and CW)
        GtkWidget* btnRow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
        GtkWidget* ccwBtn = gtk_button_new_with_label("↺ Hold CCW");
        GtkWidget* cwBtn = gtk_button_new_with_label("Hold CW ↻");
        gtk_style_context_add_class(gtk_widget_get_style_context(ccwBtn), "jog-btn");
        gtk_style_context_add_class(gtk_widget_get_style_context(cwBtn), "jog-btn");
        auto* ccwData = new JogData{i, -1};
        auto* cwData = new JogData{i, 1};
        g_signal_connect(ccwBtn, "button-press-event", G_CALLBACK(onJogPress), ccwData);
        g_signal_connect(ccwBtn, "button-release-event", G_CALLBACK(onJogRelease), ccwData);
        g_signal_connect(cwBtn, "button-press-event", G_CALLBACK(onJogPress), cwData);
        g_signal_connect(cwBtn, "button-release-event", G_CALLBACK(onJogRelease), cwData);
        gtk_box_pack_start(GTK_BOX(btnRow), ccwBtn, TRUE, TRUE, 0);
        gtk_box_pack_start(GTK_BOX(btnRow), cwBtn, TRUE, TRUE, 0);
        gtk_box_pack_start(GTK_BOX(cardBox), btnRow, TRUE, TRUE, 0);
        gtk_grid_attach(GTK_GRID(motorGrid), frame, i % 2, i / 2, 1, 1);
    }
    gtk_box_pack_start(GTK_BOX(manualPage), motorGrid, TRUE, TRUE, 0);
    // Bottom Presets Bar
    GtkWidget* presetBox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    for (int p = 0; p < 3; p++) {
        char goLbl[32], saveLbl[32];
        snprintf(goLbl, sizeof(goLbl), "Go Preset %d", p + 1);
        snprintf(saveLbl, sizeof(saveLbl), "Save P%d", p + 1);
        GtkWidget* goBtn = gtk_button_new_with_label(goLbl);
        GtkWidget* saveBtn = gtk_button_new_with_label(saveLbl);
        gtk_style_context_add_class(gtk_widget_get_style_context(goBtn), "preset-btn");
        gtk_style_context_add_class(gtk_widget_get_style_context(saveBtn), "save-btn");
        g_signal_connect(goBtn, "clicked", G_CALLBACK(onApplyPresetClicked), GINT_TO_POINTER(p));
        g_signal_connect(saveBtn, "clicked", G_CALLBACK(onSavePresetClicked), GINT_TO_POINTER(p));
        gtk_box_pack_start(GTK_BOX(presetBox), goBtn, TRUE, TRUE, 0);
        gtk_box_pack_start(GTK_BOX(presetBox), saveBtn, FALSE, FALSE, 0);
    }
    gtk_box_pack_start(GTK_BOX(manualPage), presetBox, FALSE, FALSE, 0);
    gtk_notebook_append_page(GTK_NOTEBOOK(notebook), manualPage, gtk_label_new("Manual & Presets"));
    // ------------------------------------------------------------------------
    // TAB 2: Live Camera View & Auto Mode Configuration
    // ------------------------------------------------------------------------
    GtkWidget* autoPage = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(autoPage), 8);
    // Left: Live Camera Feed with 4 Corner Overlay Boxes
    GtkWidget* camFrame = gtk_frame_new("Live Camera View (4 Corner Sensors)");
    cameraImageWidget = gtk_image_new();
    gtk_container_add(GTK_CONTAINER(camFrame), cameraImageWidget);
    gtk_box_pack_start(GTK_BOX(autoPage), camFrame, FALSE, FALSE, 0);
    // Right: Sliders & Direction Switch
    GtkWidget* settingsBox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    // Direction Switch (CCW vs CW)
    GtkWidget* dirRow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget* dirLbl = gtk_label_new("Auto Direction (Off=CCW / On=CW):");
    GtkWidget* dirSwitch = gtk_switch_new();
    gtk_switch_set_active(GTK_SWITCH(dirSwitch), TRUE);
    g_signal_connect(dirSwitch, "state-set", G_CALLBACK(onDirectionSwitchToggled), nullptr);
    gtk_box_pack_start(GTK_BOX(dirRow), dirLbl, TRUE, TRUE, 0);
    gtk_box_pack_end(GTK_BOX(dirRow), dirSwitch, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(settingsBox), dirRow, FALSE, FALSE, 2);
    // Slider 1: Fin Rotation Amount (15° to 360°, where 360° = 3 motor revs)
    gtk_box_pack_start(GTK_BOX(settingsBox), gtk_label_new("Fin Rotation per Trigger (Degrees; 360° = 3 Motor Revs):"), FALSE, FALSE, 0);
    GtkWidget* degSlider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 15, 360, 15);
    gtk_range_set_value(GTK_RANGE(degSlider), 90);
    g_signal_connect(degSlider, "value-changed", G_CALLBACK(onDegreesSliderChanged), nullptr);
    gtk_box_pack_start(GTK_BOX(settingsBox), degSlider, FALSE, FALSE, 0);
    // Slider 2: Low Light Threshold
    gtk_box_pack_start(GTK_BOX(settingsBox), gtk_label_new("Dark Threshold (0 - 255):"), FALSE, FALSE, 0);
    GtkWidget* lowSlider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 10, 240, 5);
    gtk_range_set_value(GTK_RANGE(lowSlider), 100);
    g_signal_connect(lowSlider, "value-changed", G_CALLBACK(onLowThreshChanged), nullptr);
    gtk_box_pack_start(GTK_BOX(settingsBox), lowSlider, FALSE, FALSE, 0);
    // Slider 3: High Light Threshold
    gtk_box_pack_start(GTK_BOX(settingsBox), gtk_label_new("Bright Threshold (0 - 255):"), FALSE, FALSE, 0);
    GtkWidget* highSlider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 15, 250, 5);
    gtk_range_set_value(GTK_RANGE(highSlider), 150);
    g_signal_connect(highSlider, "value-changed", G_CALLBACK(onHighThreshChanged), nullptr);
    gtk_box_pack_start(GTK_BOX(settingsBox), highSlider, FALSE, FALSE, 0);
    // Slider 4: Corner Box Size (%)
    gtk_box_pack_start(GTK_BOX(settingsBox), gtk_label_new("Corner Sensor Box Size (% of Frame):"), FALSE, FALSE, 0);
    GtkWidget* boxSlider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 10, 45, 5);
    gtk_range_set_value(GTK_RANGE(boxSlider), 25);
    g_signal_connect(boxSlider, "value-changed", G_CALLBACK(onBoxSizeChanged), nullptr);
    gtk_box_pack_start(GTK_BOX(settingsBox), boxSlider, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(autoPage), settingsBox, TRUE, TRUE, 0);
    gtk_notebook_append_page(GTK_NOTEBOOK(notebook), autoPage, gtk_label_new("Camera & Auto Mode"));
    // Start 60ms UI refresh timer
    g_timeout_add(60, onUiRefreshTimer, nullptr);
    gtk_widget_show_all(window);
    gtk_main();
    // Clean shutdown
    appRunning = false;
    for (auto& t : workers) {
        if (t.joinable()) t.join();
    }
    if (camThread.joinable()) camThread.join();
    shutdownHardware();
    return 0;
}
