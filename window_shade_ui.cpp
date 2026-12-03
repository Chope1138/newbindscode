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
#include <deque>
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
const char* MACRO_FILE = "macros.cfg";

// Auto mode macros. 1 macro "turn" = 1 full turn of the top fin.
// If you want 1 turn to mean 1 motor shaft turn, change this to HALF_STEPS_PER_MOTOR_REV.
const int HALF_STEPS_PER_MACRO_TURN = HALF_STEPS_PER_FIN_REV;
const int MACRO_STEPS = 8;           // Moves available in each macro
const double MAX_MACRO_TURNS = 20.0;  // Largest amount for one move
const int MACRO_PAUSE_MS = 250;       // Rest between moves before reversing

// Speed levels 1..10 -> delay between half-steps in microseconds (level 5 = original 5 ms)
const int SPEED_DELAY_US[10] = {12000, 10000, 8000, 6500, 5000, 4000, 3500, 3000, 2500, 2000};
const int DEFAULT_SPEED = 5;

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
    std::atomic<bool> autoMove{false};    // true while running a macro (uses auto speed)
    std::deque<long> macroQueue;          // Remaining macro moves (guarded by moveMutex)
};

Motor motors[MOTOR_COUNT];
std::mutex gpioMutex[MOTOR_COUNT];
std::mutex moveMutex[MOTOR_COUNT];
std::atomic<bool> appRunning{true};

// Auto Camera Configuration (Updated by UI sliders/switches)
struct AutoConfig {
    std::atomic<bool> enabled{false};
    std::atomic<int> lowThreshold{100};
    std::atomic<int> highThreshold{150};
    std::atomic<int> autoSpeed{DEFAULT_SPEED};    // Speed level for macros
    std::atomic<int> manualSpeed{DEFAULT_SPEED};  // Speed level for hold buttons & presets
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

// Macros: [motor][0 = Bright, 1 = Dark][move number]
struct MacroMove {
    int direction = -1;  // -1 = CCW, +1 = CW
    double turns = 0.0;  // 0 = this move is skipped
};
MacroMove macros[MOTOR_COUNT][2][MACRO_STEPS];
std::mutex macroMutex;  // Guards the macros table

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
int speedToDelayUs(int level) {
    if (level < 1) level = 1;
    if (level > 10) level = 10;
    return SPEED_DELAY_US[level - 1];
}

// Queue up a motor's Bright (0) or Dark (1) macro. Returns false if busy or empty.
bool startMacro(int idx, int condition) {
    std::deque<long> moves;
    {
        std::lock_guard<std::mutex> lock(macroMutex);
        for (int s = 0; s < MACRO_STEPS; s++) {
            const MacroMove& m = macros[idx][condition][s];
            long steps = std::lround(m.turns * HALF_STEPS_PER_MACRO_TURN);
            if (steps > 0) moves.push_back(m.direction * steps);
        }
    }
    std::lock_guard<std::mutex> lock(moveMutex[idx]);
    if (moves.empty() || motors[idx].hasTarget || !motors[idx].macroQueue.empty() ||
        motors[idx].jogDirection != 0) {
        return false;
    }
    motors[idx].macroQueue = moves;
    return true;
}

bool isMotorBusy(int idx) {
    std::lock_guard<std::mutex> lock(moveMutex[idx]);
    return motors[idx].hasTarget || !motors[idx].macroQueue.empty() || motors[idx].jogDirection != 0;
}

// Stop a running macro (leaves preset moves alone)
void cancelMacro(int idx) {
    std::lock_guard<std::mutex> lock(moveMutex[idx]);
    motors[idx].macroQueue.clear();
    if (motors[idx].autoMove) {
        motors[idx].hasTarget = false;
        motors[idx].autoMove = false;
    }
}

// Stop any automatic movement: macros and preset moves
void cancelAllMoves(int idx) {
    std::lock_guard<std::mutex> lock(moveMutex[idx]);
    motors[idx].macroQueue.clear();
    motors[idx].hasTarget = false;
    motors[idx].autoMove = false;
}

void motorWorkerThread(int idx) {
    while (appRunning) {
        int jog = motors[idx].jogDirection.load();
        if (jog != 0) {
            // Manual hold-to-turn overrides target moves
            cancelAllMoves(idx);
            stepMotorOnce(idx, jog);
            usleep(speedToDelayUs(autoCfg.manualSpeed));
            continue;
        }

        int dir = 0;
        bool isMacro = false;
        bool finishedMove = false;
        {
            std::lock_guard<std::mutex> lock(moveMutex[idx]);
            // Load the next macro move when the motor is free
            if (!motors[idx].hasTarget && !motors[idx].macroQueue.empty()) {
                motors[idx].targetSteps = motors[idx].positionSteps.load() + motors[idx].macroQueue.front();
                motors[idx].macroQueue.pop_front();
                motors[idx].autoMove = true;
                motors[idx].hasTarget = true;
            }
            if (motors[idx].hasTarget) {
                long current = motors[idx].positionSteps.load();
                long target = motors[idx].targetSteps.load();
                isMacro = motors[idx].autoMove;
                if (current < target) {
                    dir = 1;
                    stepMotorOnce(idx, dir);
                } else if (current > target) {
                    dir = -1;
                    stepMotorOnce(idx, dir);
                } else {
                    motors[idx].hasTarget = false;
                    motors[idx].autoMove = false;
                    finishedMove = true;
                }
            }
        }

        if (dir != 0) {
            usleep(speedToDelayUs(isMacro ? autoCfg.autoSpeed : autoCfg.manualSpeed));
        } else {
            releaseMotorCoil(idx);
            usleep(finishedMove && isMacro ? MACRO_PAUSE_MS * 1000 : 15000);  // 15ms idle sleep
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
                if (lastCornerBand[i] == 0) {
                    lastCornerBand[i] = currentBand;
                } else if (currentBand != lastCornerBand[i] && !isMotorBusy(i)) {
                    // Light changed: run this motor's macro. If the motor is still busy,
                    // we wait and check again once it finishes.
                    if (autoCfg.enabled) startMacro(i, currentBand == 3 ? 0 : 1);
                    lastCornerBand[i] = currentBand;
                }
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
void saveMacrosToDisk() {
    std::ofstream out(MACRO_FILE);
    if (!out) return;
    std::lock_guard<std::mutex> lock(macroMutex);
    for (int m = 0; m < MOTOR_COUNT; m++)
        for (int c = 0; c < 2; c++)
            for (int s = 0; s < MACRO_STEPS; s++)
                out << macros[m][c][s].direction << " " << macros[m][c][s].turns << "\n";
}
void loadMacrosFromDisk() {
    std::ifstream in(MACRO_FILE);
    if (!in) return;
    std::lock_guard<std::mutex> lock(macroMutex);
    for (int m = 0; m < MOTOR_COUNT; m++)
        for (int c = 0; c < 2; c++)
            for (int s = 0; s < MACRO_STEPS; s++) {
                int direction;
                double turns;
                if (!(in >> direction >> turns)) return;
                macros[m][c][s].direction = direction > 0 ? 1 : -1;
                macros[m][c][s].turns = std::fmin(std::fmax(turns, 0.0), MAX_MACRO_TURNS);
            }
}
// ============================================================================
// 7. GTK3 Touch UI Callbacks & Widgets
// ============================================================================
GtkWidget* motorPosLabels[MOTOR_COUNT];
GtkWidget* cameraImageWidget = nullptr;
GtkWidget* statusLabel = nullptr;
GtkWidget* autoSwitch = nullptr;
// Turn auto mode off and keep the on-screen switch in sync
void turnAutoOff() {
    autoCfg.enabled = false;
    gtk_switch_set_active(GTK_SWITCH(autoSwitch), FALSE);
    for (int i = 0; i < MOTOR_COUNT; i++) cancelMacro(i);
}
// Hold-to-rotate button press/release handlers
struct JogData {
    int motorIdx;
    int direction;
};
gboolean onJogPress(GtkWidget*, GdkEventButton*, gpointer userData) {
    auto* data = static_cast<JogData*>(userData);
    turnAutoOff();  // Safety: pause auto mode during manual override
    cancelAllMoves(data->motorIdx);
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
    cancelAllMoves(idx);
    motors[idx].positionSteps = 0;
}
void onApplyPresetClicked(GtkWidget*, gpointer userData) {
    int p = GPOINTER_TO_INT(userData);
    turnAutoOff();
    for (int i = 0; i < MOTOR_COUNT; i++) {
        cancelAllMoves(i);
        std::lock_guard<std::mutex> lock(moveMutex[i]);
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
    if (!state) {
        for (int i = 0; i < MOTOR_COUNT; i++) cancelMacro(i);
    }
    gtk_switch_set_state(sw, state);
    gtk_label_set_text(GTK_LABEL(statusLabel),
                       state ? "Auto Camera Mode: ACTIVE" : "Auto Camera Mode: OFF (Manual)");
    return TRUE;  // We already set the switch state ourselves
}
void onStopAllClicked(GtkWidget*, gpointer) {
    turnAutoOff();
    for (int i = 0; i < MOTOR_COUNT; i++) {
        motors[i].jogDirection = 0;
        cancelAllMoves(i);
    }
    gtk_label_set_text(GTK_LABEL(statusLabel), "All motors stopped");
}
void onManualSpeedChanged(GtkRange* range, gpointer) {
    autoCfg.manualSpeed = static_cast<int>(std::lround(gtk_range_get_value(range)));
}
void onAutoSpeedChanged(GtkRange* range, gpointer) {
    autoCfg.autoSpeed = static_cast<int>(std::lround(gtk_range_get_value(range)));
}
// Macro editor callbacks
struct MacroSlot {
    int motorIdx;
    int condition;
    int step;
};
void onMacroDirectionChanged(GtkComboBox* combo, gpointer userData) {
    auto* slot = static_cast<MacroSlot*>(userData);
    {
        std::lock_guard<std::mutex> lock(macroMutex);
        macros[slot->motorIdx][slot->condition][slot->step].direction =
            gtk_combo_box_get_active(combo) == 1 ? 1 : -1;
    }
    saveMacrosToDisk();
}
void onMacroTurnsChanged(GtkSpinButton* spin, gpointer userData) {
    auto* slot = static_cast<MacroSlot*>(userData);
    {
        std::lock_guard<std::mutex> lock(macroMutex);
        macros[slot->motorIdx][slot->condition][slot->step].turns = gtk_spin_button_get_value(spin);
    }
    saveMacrosToDisk();
}
void onTestMacroClicked(GtkWidget*, gpointer userData) {
    auto* slot = static_cast<MacroSlot*>(userData);
    char msg[96];
    const char* name = slot->condition == 0 ? "Bright" : "Dark";
    if (startMacro(slot->motorIdx, slot->condition)) {
        snprintf(msg, sizeof(msg), "Running Motor %d %s macro...", slot->motorIdx + 1, name);
    } else {
        snprintf(msg, sizeof(msg), "Motor %d is busy or its %s macro is empty", slot->motorIdx + 1, name);
    }
    gtk_label_set_text(GTK_LABEL(statusLabel), msg);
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
// Adds a title label plus a slider to a vertical box
void addLabeledSlider(GtkWidget* box, const char* text, double min, double max, double step,
                      double value, GCallback callback) {
    GtkWidget* label = gtk_label_new(text);
    gtk_widget_set_halign(label, GTK_ALIGN_START);
    gtk_label_set_line_wrap(GTK_LABEL(label), TRUE);
    gtk_style_context_add_class(gtk_widget_get_style_context(label), "slider-title");
    GtkWidget* slider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, min, max, step);
    gtk_scale_set_value_pos(GTK_SCALE(slider), GTK_POS_RIGHT);
    gtk_range_set_value(GTK_RANGE(slider), value);
    g_signal_connect(slider, "value-changed", callback, nullptr);
    gtk_box_pack_start(GTK_BOX(box), label, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(box), slider, FALSE, FALSE, 0);
}
// Builds one motor's macro sub-menu (Bright column and Dark column)
GtkWidget* buildMacroPage(int motorIdx) {
    GtkWidget* scroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll), GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    GtkWidget* columns = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 16);
    gtk_container_set_border_width(GTK_CONTAINER(columns), 6);
    gtk_box_set_homogeneous(GTK_BOX(columns), TRUE);
    gtk_container_add(GTK_CONTAINER(scroll), columns);
    for (int c = 0; c < 2; c++) {
        GtkWidget* grid = gtk_grid_new();
        gtk_grid_set_row_spacing(GTK_GRID(grid), 4);
        gtk_grid_set_column_spacing(GTK_GRID(grid), 6);
        GtkWidget* heading = gtk_label_new(c == 0 ? "When BRIGHT" : "When DARK");
        gtk_style_context_add_class(gtk_widget_get_style_context(heading), "motor-title");
        GtkWidget* testBtn = gtk_button_new_with_label("Test");
        gtk_style_context_add_class(gtk_widget_get_style_context(testBtn), "preset-btn");
        auto* testSlot = new MacroSlot{motorIdx, c, 0};
        g_signal_connect(testBtn, "clicked", G_CALLBACK(onTestMacroClicked), testSlot);
        gtk_grid_attach(GTK_GRID(grid), heading, 0, 0, 2, 1);
        gtk_grid_attach(GTK_GRID(grid), testBtn, 2, 0, 1, 1);
        for (int s = 0; s < MACRO_STEPS; s++) {
            char name[16];
            snprintf(name, sizeof(name), "Move %d", s + 1);
            GtkWidget* combo = gtk_combo_box_text_new();
            gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(combo), "CCW");
            gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(combo), "CW");
            gtk_combo_box_set_active(GTK_COMBO_BOX(combo), macros[motorIdx][c][s].direction > 0 ? 1 : 0);
            GtkWidget* spin = gtk_spin_button_new_with_range(0.0, MAX_MACRO_TURNS, 0.25);
            gtk_spin_button_set_digits(GTK_SPIN_BUTTON(spin), 2);
            gtk_spin_button_set_value(GTK_SPIN_BUTTON(spin), macros[motorIdx][c][s].turns);
            gtk_widget_set_hexpand(spin, TRUE);
            auto* slot = new MacroSlot{motorIdx, c, s};
            g_signal_connect(combo, "changed", G_CALLBACK(onMacroDirectionChanged), slot);
            g_signal_connect(spin, "value-changed", G_CALLBACK(onMacroTurnsChanged), slot);
            gtk_grid_attach(GTK_GRID(grid), gtk_label_new(name), 0, s + 1, 1, 1);
            gtk_grid_attach(GTK_GRID(grid), combo, 1, s + 1, 1, 1);
            gtk_grid_attach(GTK_GRID(grid), spin, 2, s + 1, 1, 1);
        }
        gtk_box_pack_start(GTK_BOX(columns), grid, TRUE, TRUE, 0);
    }
    return scroll;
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
        "label.pos-text { font-size: 13px; color: #cbd5e1; }"
        "label.slider-title { font-size: 13px; font-weight: bold; color: #f0f4f8; }"
        "button.stop-btn { background: #dc2626; color: white; }"
        "spinbutton button { padding: 2px 8px; min-height: 24px; }";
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
    loadMacrosFromDisk();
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
    autoSwitch = gtk_switch_new();
    g_signal_connect(autoSwitch, "state-set", G_CALLBACK(onAutoSwitchToggled), nullptr);
    gtk_box_pack_end(GTK_BOX(topBar), autoSwitch, FALSE, FALSE, 4);
    gtk_box_pack_end(GTK_BOX(topBar), autoLbl, FALSE, FALSE, 4);
    GtkWidget* stopBtn = gtk_button_new_with_label("STOP ALL");
    gtk_style_context_add_class(gtk_widget_get_style_context(stopBtn), "stop-btn");
    g_signal_connect(stopBtn, "clicked", G_CALLBACK(onStopAllClicked), nullptr);
    gtk_box_pack_end(GTK_BOX(topBar), stopBtn, FALSE, FALSE, 8);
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
    // Manual speed slider
    GtkWidget* speedRow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget* speedLbl = gtk_label_new("Manual & Preset Speed (1 = slow, 10 = fast):");
    gtk_style_context_add_class(gtk_widget_get_style_context(speedLbl), "slider-title");
    GtkWidget* speedSlider = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 1, 10, 1);
    gtk_scale_set_value_pos(GTK_SCALE(speedSlider), GTK_POS_RIGHT);
    gtk_range_set_value(GTK_RANGE(speedSlider), DEFAULT_SPEED);
    g_signal_connect(speedSlider, "value-changed", G_CALLBACK(onManualSpeedChanged), nullptr);
    gtk_box_pack_start(GTK_BOX(speedRow), speedLbl, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(speedRow), speedSlider, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(manualPage), speedRow, FALSE, FALSE, 0);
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
    // Right: Labeled sliders
    GtkWidget* settingsScroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(settingsScroll), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    GtkWidget* settingsBox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_add(GTK_CONTAINER(settingsScroll), settingsBox);
    addLabeledSlider(settingsBox, "Auto Mode Speed (1 = slow, 10 = fast)",
                     1, 10, 1, DEFAULT_SPEED, G_CALLBACK(onAutoSpeedChanged));
    addLabeledSlider(settingsBox, "Dark Threshold: at or below this runs the DARK macro",
                     10, 240, 5, 100, G_CALLBACK(onLowThreshChanged));
    addLabeledSlider(settingsBox, "Bright Threshold: at or above this runs the BRIGHT macro",
                     15, 250, 5, 150, G_CALLBACK(onHighThreshChanged));
    addLabeledSlider(settingsBox, "Sensor Box Size: % of camera picture used per corner",
                     10, 45, 5, 25, G_CALLBACK(onBoxSizeChanged));
    gtk_box_pack_start(GTK_BOX(autoPage), settingsScroll, TRUE, TRUE, 0);
    // Auto mode sub-menus: camera settings + one macro page per motor
    GtkWidget* autoNotebook = gtk_notebook_new();
    gtk_notebook_append_page(GTK_NOTEBOOK(autoNotebook), autoPage, gtk_label_new("Camera & Sliders"));
    for (int i = 0; i < MOTOR_COUNT; i++) {
        char tabName[24];
        snprintf(tabName, sizeof(tabName), "M%d Macro", i + 1);
        gtk_notebook_append_page(GTK_NOTEBOOK(autoNotebook), buildMacroPage(i), gtk_label_new(tabName));
    }
    gtk_notebook_append_page(GTK_NOTEBOOK(notebook), autoNotebook, gtk_label_new("Camera & Auto Mode"));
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
