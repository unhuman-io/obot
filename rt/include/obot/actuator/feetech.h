// Feetech STS serial bus servos (the STS3215 of the SO-101 arm) as motor-realtime Motors.
//
// The servos share one half-duplex serial line (1 Mbit/s); a frame for all six takes a few
// milliseconds, too long for the control cycle. So a FeetechBus owns the line and runs its
// own thread: it sends the newest goal positions to every servo in one packet and reads
// their positions back, about 200 times a second. The FeetechMotor of each joint only
// exchanges numbers with that thread, without waiting, so the realtime cycle never blocks
// on the serial line. A FeetechMotor speaks the obot firmware's MotorCommand and
// MotorStatus, so the rest of obot-rtd treats it like any other drive:
//
//   OPEN, DAMPED, CLEAR_FAULTS   torque off (a servo has no damped mode: the joint goes limp)
//   POSITION                     torque on, goal = position_desired
//   STATE                        the same with state.position_desired, if state.kp > 0
//                                (the servo's own position loop; the gains are its own)
//   anything else                torque off and FAULT
//
// Positions are radians from the middle of the servo's range: step 2048 is 0, 4096 steps a
// turn. The calibration (so101.py range) put each joint's middle of travel at 2047.
// A status is only handed out while it is younger than `stale_after_ns`; after that the
// motor reads nothing, and obot-rtd's communication watchdog faults the joint. The thread
// turns a servo's torque off when its commands stop for `command_timeout_ns`.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <motor.h>

namespace obot::actuator::feetech {

// --- The protocol (Feetech SCS/STS, like Dynamixel 1.0) ------------------------------------

constexpr uint8_t kBroadcast = 0xFE;
enum Instruction : uint8_t { kPing = 0x01, kRead = 0x02, kWrite = 0x03, kSyncRead = 0x82, kSyncWrite = 0x83 };

// STS3215 control table.
namespace reg {
constexpr uint8_t kMinLimit = 9, kMaxLimit = 11;  // 2 bytes each
constexpr uint8_t kTorqueEnable = 40;
constexpr uint8_t kAcceleration = 41;
constexpr uint8_t kGoal = 42;          // 2 bytes
constexpr uint8_t kGoalSpeed = 46;     // 2 bytes, 0 = as fast as it goes
constexpr uint8_t kTorqueLimit = 48;   // 2 bytes, 1000 = full
constexpr uint8_t kPosition = 56;      // 2 bytes; then speed (58), load (60), voltage (62),
constexpr uint8_t kStatusLength = 15;  // temperature (63) ... current (69, 2 bytes): 56..70
}  // namespace reg

// The error byte of a reply.
namespace err {
constexpr uint8_t kVoltage = 0x01, kAngle = 0x02, kOverheat = 0x04, kOvercurrent = 0x08, kOverload = 0x20;
}

constexpr int kStepsPerTurn = 4096;
constexpr int kMiddle = 2048;
float steps_to_rad(int steps);
int rad_to_steps(float rad);
// Numbers with the sign in bit `bit` and the magnitude below it.
int sign_magnitude(unsigned value, int bit);

std::vector<uint8_t> packet(uint8_t id, uint8_t instruction, const std::vector<uint8_t>& params = {});

struct Reply {
    uint8_t id = 0;
    uint8_t error = 0;
    std::vector<uint8_t> params;
};

// Takes bytes as they come and hands out the whole replies among them; garbage and
// packets with a bad checksum are skipped.
class Parser {
 public:
    void feed(const uint8_t* data, size_t size);
    std::optional<Reply> next();
    void clear() { buffer_.clear(); }

 private:
    std::vector<uint8_t> buffer_;
};

// --- The line ---------------------------------------------------------------------------

class Link {
 public:
    virtual ~Link() = default;
    virtual void write(const std::vector<uint8_t>& bytes) = 0;
    // Whatever arrives within timeout_us (returns early once something came and then the
    // line has been quiet for a moment).
    virtual std::vector<uint8_t> read(int timeout_us) = 0;
    virtual void drain() = 0;  // forget what has arrived and not been read
};

// A serial port (a USB adapter such as the CH343 of Feetech's or Waveshare's board).
std::unique_ptr<Link> open_serial(const std::string& path, int baud);

// --- The bus ----------------------------------------------------------------------------

struct ServoConfig {
    int id = 1;
    float torque_limit = 0.5f;  // of the servo's stall torque
};

struct BusOptions {
    int period_us = 5000;                      // one exchange with every servo
    // A status older than this is not handed out, and obot-rtd then faults the joint, which lets the
    // arm drop. Meanwhile a servo holds its last goal by itself, so a short silence is better sat out.
    int64_t stale_after_ns = 150'000'000;
    int priority = 45;  // SCHED_FIFO, of the thread; 0: leave it
    int64_t command_timeout_ns = 200'000'000;  // no command for this long: torque off
    int reply_timeout_us = 4000;
};

class FeetechBus {
 public:
    // Opens nothing itself: the link is given. Pings every servo (throws naming those that
    // do not answer), turns their torque off, sets their torque limit, acceleration and
    // speed, reads their position limits and starts the thread.
    FeetechBus(std::unique_ptr<Link> link, std::vector<ServoConfig> servos, BusOptions options = {});
    ~FeetechBus();  // stops the thread and turns every servo's torque off
    FeetechBus(const FeetechBus&) = delete;
    FeetechBus& operator=(const FeetechBus&) = delete;

    size_t size() const { return slots_.size(); }
    int slot_of(int id) const;  // -1 if the id is not on this bus

    // From the realtime thread; never blocks.
    void command(size_t slot, bool torque, float position_rad, int64_t now_ns);
    void clear_fault(size_t slot);

    struct Snapshot {
        float position = 0;  // rad
        float velocity = 0;  // rad/s
        float current = 0;   // A
        float load = 0;      // of the stall torque, signed
        float temperature = 0;
        float voltage = 0;
        uint8_t error = 0;    // the servo's error byte
        bool fault = false;   // latched: an overload, overheat or overcurrent, or lost commands
        bool torque = false;  // what the servo was last told
        int64_t time_ns = 0;  // when it was read
        uint64_t count = 0;   // statuses read so far
    };
    // False if no status younger than stale_after_ns.
    bool snapshot(size_t slot, int64_t now_ns, Snapshot& out) const;

    // One exchange, for tests (the thread is not started when options.period_us is 0).
    void exchange(int64_t now_ns);

 private:
    struct Slot {
        ServoConfig config;
        int min_steps = 0, max_steps = kStepsPerTurn - 1;
        std::atomic<bool> want_torque{false};
        std::atomic<int32_t> goal{kMiddle};
        std::atomic<int64_t> command_ns{0};
        std::atomic<bool> clear{false};
        // read by the realtime thread
        std::atomic<int32_t> position{kMiddle};
        std::atomic<int32_t> velocity{0};  // steps/s
        std::atomic<int32_t> current{0};   // mA
        std::atomic<int32_t> load{0};      // per mille
        std::atomic<int32_t> temperature{0};
        std::atomic<int32_t> voltage{0};  // 0.1 V
        std::atomic<uint8_t> error{0};
        std::atomic<bool> fault{false};
        std::atomic<bool> torque{false};
        std::atomic<int64_t> time_ns{0};
        std::atomic<uint64_t> count{0};
    };

    std::optional<Reply> transact(uint8_t id, uint8_t instruction, const std::vector<uint8_t>& params);
    bool write_reg(uint8_t id, uint8_t addr, int value, int size);
    std::optional<int> read_reg(uint8_t id, uint8_t addr, int size);
    void take_status(Slot& s, const Reply& r, int64_t now_ns);
    void run();

    std::unique_ptr<Link> link_;
    BusOptions options_;
    std::vector<std::unique_ptr<Slot>> slots_;
    Parser parser_;
    bool sync_read_ = true;  // falls back to one READ per servo if the servos do not answer it
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// The servos named by a bus interface "feetech:<path>", shared by its joints.
std::shared_ptr<FeetechBus> open_bus(const std::string& path, int baud, std::vector<ServoConfig> servos);

// --- One joint ---------------------------------------------------------------------------

class FeetechMotor : public Motor {
 public:
    FeetechMotor(const std::string& name, std::shared_ptr<FeetechBus> bus, int id);
    ~FeetechMotor() override;

    ssize_t write() override;
    ssize_t read() override;
    ssize_t aread() override { return 0; }
    int set_nonblock() override { return 0; }
    int clear_nonblock() override { return 0; }
    int lock() override { return 0; }
    void set_timeout_ms(int) override {}
    int get_timeout_ms() const override { return 0; }

 private:
    std::shared_ptr<FeetechBus> bus_;
    size_t slot_ = 0;
    uint8_t mode_ = 0;  // the mode the last command asked for
    bool mode_ok_ = true;
    uint32_t host_timestamp_ = 0;
    uint32_t rr_ = 0;
};

}  // namespace obot::actuator::feetech
