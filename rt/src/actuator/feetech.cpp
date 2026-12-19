#include "obot/actuator/feetech.h"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

#include "obot/rt/realtime.h"

namespace obot::actuator::feetech {

namespace {
int64_t mono_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
constexpr float kRadPerStep = 2.0f * std::numbers::pi_v<float> / kStepsPerTurn;
}  // namespace

float steps_to_rad(int steps) {
    return static_cast<float>(steps - kMiddle) * kRadPerStep;
}

int rad_to_steps(float rad) {
    return static_cast<int>(std::lround(rad / kRadPerStep)) + kMiddle;
}

int sign_magnitude(unsigned value, int bit) {
    const unsigned magnitude = value & ((1u << bit) - 1u);
    return (value & (1u << bit)) ? -static_cast<int>(magnitude) : static_cast<int>(magnitude);
}

std::vector<uint8_t> packet(uint8_t id, uint8_t instruction, const std::vector<uint8_t>& params) {
    std::vector<uint8_t> p{0xFF, 0xFF, id, static_cast<uint8_t>(params.size() + 2), instruction};
    p.insert(p.end(), params.begin(), params.end());
    unsigned sum = 0;
    for (size_t i = 2; i < p.size(); ++i) sum += p[i];
    p.push_back(static_cast<uint8_t>(~sum & 0xFF));
    return p;
}

void Parser::feed(const uint8_t* data, size_t size) {
    buffer_.insert(buffer_.end(), data, data + size);
}

std::optional<Reply> Parser::next() {
    while (true) {
        size_t start = 0;
        while (start + 1 < buffer_.size() && !(buffer_[start] == 0xFF && buffer_[start + 1] == 0xFF)) ++start;
        buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<long>(start));
        // FF FF [FF...] id length error params checksum
        size_t i = 2;
        while (i < buffer_.size() && buffer_[i] == 0xFF) ++i;
        if (buffer_.size() < i + 2) return std::nullopt;
        const uint8_t id = buffer_[i];
        const uint8_t length = buffer_[i + 1];
        if (length < 2) {
            buffer_.erase(buffer_.begin(), buffer_.begin() + 2);
            continue;
        }
        if (buffer_.size() < i + 2 + length) return std::nullopt;
        unsigned sum = id + length;
        for (size_t k = 0; k + 1 < length; ++k) sum += buffer_[i + 2 + k];
        const uint8_t checksum = buffer_[i + 1 + length];
        if (static_cast<uint8_t>(~sum & 0xFF) != checksum) {
            buffer_.erase(buffer_.begin(), buffer_.begin() + 2);
            continue;
        }
        Reply r;
        r.id = id;
        r.error = buffer_[i + 2];
        r.params.assign(buffer_.begin() + static_cast<long>(i + 3),
                        buffer_.begin() + static_cast<long>(i + 1 + length));
        buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<long>(i + 2 + length));
        return r;
    }
}

// --- Serial port -----------------------------------------------------------------------------

namespace {
class SerialLink : public Link {
 public:
    SerialLink(const std::string& path, int baud) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("feetech: cannot open " + path + ": " + std::strerror(errno));
        termios t{};
        if (tcgetattr(fd_, &t) != 0) fail("tcgetattr");
        cfmakeraw(&t);
        t.c_cflag |= CLOCAL | CREAD;
        t.c_cflag &= ~(CSTOPB | CRTSCTS);
        t.c_cc[VMIN] = 0;
        t.c_cc[VTIME] = 0;
        speed_t speed;
        switch (baud) {
            case 1'000'000:
                speed = B1000000;
                break;
            case 500'000:
                speed = B500000;
                break;
            case 115'200:
                speed = B115200;
                break;
            case 57'600:
                speed = B57600;
                break;
            default:
                ::close(fd_);
                throw std::runtime_error("feetech: unsupported baud rate " + std::to_string(baud));
        }
        cfsetispeed(&t, speed);
        cfsetospeed(&t, speed);
        if (tcsetattr(fd_, TCSANOW, &t) != 0) fail("tcsetattr");
        tcflush(fd_, TCIOFLUSH);
    }
    ~SerialLink() override { ::close(fd_); }

    void write(const std::vector<uint8_t>& bytes) override {
        size_t done = 0;
        while (done < bytes.size()) {
            const ssize_t n = ::write(fd_, bytes.data() + done, bytes.size() - done);
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno != EAGAIN && errno != EINTR) {
                return;  // a missing reply will tell
            } else {
                pollfd p{fd_, POLLOUT, 0};
                ::poll(&p, 1, 2);
            }
        }
        tcdrain(fd_);
    }

    std::vector<uint8_t> read(int timeout_us) override {
        std::vector<uint8_t> out;
        pollfd p{fd_, POLLIN, 0};
        timespec ts{0, static_cast<long>(timeout_us) * 1000};
        if (::ppoll(&p, 1, &ts, nullptr) <= 0) return out;
        uint8_t buf[256];
        const ssize_t n = ::read(fd_, buf, sizeof(buf));
        if (n > 0) out.assign(buf, buf + n);
        return out;
    }

    void drain() override { tcflush(fd_, TCIFLUSH); }

 private:
    [[noreturn]] void fail(const char* what) {
        const std::string e = std::strerror(errno);
        ::close(fd_);
        throw std::runtime_error("feetech: " + path_ + ": " + what + ": " + e);
    }
    std::string path_;
    int fd_ = -1;
};
}  // namespace

std::unique_ptr<Link> open_serial(const std::string& path, int baud) {
    return std::make_unique<SerialLink>(path, baud);
}

// --- Bus -------------------------------------------------------------------------------------

FeetechBus::FeetechBus(std::unique_ptr<Link> link, std::vector<ServoConfig> servos, BusOptions options)
    : link_(std::move(link)), options_(options) {
    std::string missing;
    for (const ServoConfig& c : servos) {
        auto s = std::make_unique<Slot>();
        s->config = c;
        const uint8_t id = static_cast<uint8_t>(c.id);
        bool there = false;
        for (int attempt = 0; attempt < 3 && !there; ++attempt) there = transact(id, kPing, {}).has_value();
        if (!there) {
            missing += (missing.empty() ? "" : ", ") + std::to_string(c.id);
            slots_.push_back(std::move(s));
            continue;
        }
        write_reg(id, reg::kTorqueEnable, 0, 1);
        const int limit = std::clamp(static_cast<int>(std::lround(c.torque_limit * 1000)), 0, 1000);
        write_reg(id, reg::kTorqueLimit, limit, 2);
        write_reg(id, reg::kAcceleration, 0, 1);  // follow the goals as they come: the
        write_reg(id, reg::kGoalSpeed, 0, 2);     // trajectory is shaped by obot-rtd
        if (auto v = read_reg(id, reg::kMinLimit, 2)) s->min_steps = *v;
        if (auto v = read_reg(id, reg::kMaxLimit, 2)) s->max_steps = *v;
        if (s->max_steps <= s->min_steps) {  // 0..0 is the servo's wheel mode
            s->min_steps = 0;
            s->max_steps = kStepsPerTurn - 1;
        }
        if (auto v = read_reg(id, reg::kPosition, 2)) s->goal = *v;
        slots_.push_back(std::move(s));
    }
    if (!missing.empty()) throw std::runtime_error("feetech: no answer from servo id " + missing);
    if (options_.period_us > 0) thread_ = std::thread([this] { run(); });
}

FeetechBus::~FeetechBus() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    for (auto& s : slots_) write_reg(static_cast<uint8_t>(s->config.id), reg::kTorqueEnable, 0, 1);
}

int FeetechBus::slot_of(int id) const {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i]->config.id == id) return static_cast<int>(i);
    }
    return -1;
}

void FeetechBus::command(size_t slot, bool torque, float position_rad, int64_t now_ns) {
    Slot& s = *slots_[slot];
    s.goal.store(std::clamp(rad_to_steps(position_rad), s.min_steps, s.max_steps), std::memory_order_relaxed);
    s.want_torque.store(torque, std::memory_order_relaxed);
    s.command_ns.store(now_ns, std::memory_order_release);
}

void FeetechBus::clear_fault(size_t slot) {
    slots_[slot]->clear.store(true);
}

bool FeetechBus::snapshot(size_t slot, int64_t now_ns, Snapshot& out) const {
    const Slot& s = *slots_[slot];
    const int64_t t = s.time_ns.load(std::memory_order_acquire);
    if (t == 0 || now_ns - t > options_.stale_after_ns) return false;
    out.position = steps_to_rad(s.position.load(std::memory_order_relaxed));
    out.velocity = static_cast<float>(s.velocity.load(std::memory_order_relaxed)) * kRadPerStep;
    out.current = static_cast<float>(s.current.load(std::memory_order_relaxed)) * 1e-3f;
    out.load = static_cast<float>(s.load.load(std::memory_order_relaxed)) * 1e-3f;
    out.temperature = static_cast<float>(s.temperature.load(std::memory_order_relaxed));
    out.voltage = static_cast<float>(s.voltage.load(std::memory_order_relaxed)) * 0.1f;
    out.error = s.error.load(std::memory_order_relaxed);
    out.fault = s.fault.load(std::memory_order_relaxed);
    out.torque = s.torque.load(std::memory_order_relaxed);
    out.time_ns = t;
    out.count = s.count.load(std::memory_order_relaxed);
    return true;
}

std::optional<Reply> FeetechBus::transact(uint8_t id, uint8_t instruction, const std::vector<uint8_t>& params) {
    link_->drain();
    parser_.clear();
    link_->write(packet(id, instruction, params));
    const int64_t deadline = mono_ns() + int64_t{options_.reply_timeout_us} * 1000;
    while (true) {
        while (auto r = parser_.next()) {
            if (r->id == id) return r;
        }
        const int64_t left_us = (deadline - mono_ns()) / 1000;
        if (left_us <= 0) return std::nullopt;
        const auto bytes = link_->read(static_cast<int>(left_us));
        parser_.feed(bytes.data(), bytes.size());
    }
}

bool FeetechBus::write_reg(uint8_t id, uint8_t addr, int value, int size) {
    std::vector<uint8_t> params{addr, static_cast<uint8_t>(value & 0xFF)};
    if (size == 2) params.push_back(static_cast<uint8_t>((value >> 8) & 0xFF));
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (transact(id, kWrite, params)) return true;
    }
    return false;
}

std::optional<int> FeetechBus::read_reg(uint8_t id, uint8_t addr, int size) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto r = transact(id, kRead, {addr, static_cast<uint8_t>(size)});
        if (r && static_cast<int>(r->params.size()) == size) {
            return size == 2 ? r->params[0] | (r->params[1] << 8) : r->params[0];
        }
    }
    return std::nullopt;
}

void FeetechBus::take_status(Slot& s, const Reply& r, int64_t now_ns) {
    if (r.params.size() != reg::kStatusLength) return;
    const auto u16 = [&](int at) { return static_cast<unsigned>(r.params[at] | (r.params[at + 1] << 8)); };
    s.position.store(static_cast<int32_t>(u16(0)), std::memory_order_relaxed);
    s.velocity.store(sign_magnitude(u16(2), 15), std::memory_order_relaxed);
    s.load.store(sign_magnitude(u16(4), 10), std::memory_order_relaxed);
    s.voltage.store(r.params[6], std::memory_order_relaxed);
    // Now and then a servo reports a temperature many degrees off, once (39 among 29s at rest, over
    // the fault limit while moving). A motor does not warm that fast: one degree per reading at most.
    const int before = s.temperature.load(std::memory_order_relaxed);
    const int reported = r.params[7];
    s.temperature.store(
        s.count.load(std::memory_order_relaxed) == 0 ? reported : std::clamp(reported, before - 1, before + 1),
        std::memory_order_relaxed);
    s.current.store(static_cast<int32_t>(std::lround(sign_magnitude(u16(13), 15) * 6.5)), std::memory_order_relaxed);
    s.error.store(r.error, std::memory_order_relaxed);
    if (r.error & (err::kOverheat | err::kOvercurrent | err::kOverload)) s.fault.store(true);
    s.count.fetch_add(1, std::memory_order_relaxed);
    s.time_ns.store(now_ns, std::memory_order_release);
}

void FeetechBus::exchange(int64_t now_ns) {
    // Torque on or off where that changed.
    for (auto& sp : slots_) {
        Slot& s = *sp;
        const uint8_t id = static_cast<uint8_t>(s.config.id);
        if (s.clear.exchange(false)) s.fault = false;
        const bool want = s.want_torque.load(std::memory_order_relaxed);
        const bool lost = now_ns - s.command_ns.load(std::memory_order_acquire) > options_.command_timeout_ns;
        if (want && lost && s.torque) s.fault = true;  // obot-rtd stopped sending: latch it
        const bool on = want && !lost && !s.fault;
        if (on != s.torque.load()) {
            if (on) write_reg(id, reg::kGoal, s.goal.load(), 2);
            if (write_reg(id, reg::kTorqueEnable, on ? 1 : 0, 1)) s.torque = on;
        }
    }
    // Every goal in one packet.
    std::vector<uint8_t> goals{reg::kGoal, 2};
    for (auto& s : slots_) {
        if (!s->torque) continue;
        const int g = s->goal.load(std::memory_order_relaxed);
        goals.insert(goals.end(), {static_cast<uint8_t>(s->config.id), static_cast<uint8_t>(g & 0xFF),
                                   static_cast<uint8_t>((g >> 8) & 0xFF)});
    }
    if (goals.size() > 2) {
        link_->write(packet(kBroadcast, kSyncWrite, goals));
    }
    // Every status: in one packet if the servos take SYNC READ, else one by one.
    size_t got = 0;
    if (sync_read_) {
        std::vector<uint8_t> params{reg::kPosition, reg::kStatusLength};
        for (auto& s : slots_) params.push_back(static_cast<uint8_t>(s->config.id));
        link_->drain();
        parser_.clear();
        link_->write(packet(kBroadcast, kSyncRead, params));
        const int64_t deadline =
            mono_ns() + int64_t{options_.reply_timeout_us} * 1000 * static_cast<int64_t>(slots_.size());
        while (got < slots_.size()) {
            while (auto r = parser_.next()) {
                const int slot = slot_of(r->id);
                if (slot >= 0) {
                    take_status(*slots_[static_cast<size_t>(slot)], *r, now_ns);
                    ++got;
                }
            }
            if (got >= slots_.size()) break;
            const int64_t left_us = (deadline - mono_ns()) / 1000;
            if (left_us <= 0) break;
            const auto bytes = link_->read(static_cast<int>(left_us));
            parser_.feed(bytes.data(), bytes.size());
        }
        if (got == 0 && slots_.front()->count == 0) sync_read_ = false;  // never answered: read one by one
    }
    if (!sync_read_) {
        for (auto& s : slots_) {
            auto r = transact(static_cast<uint8_t>(s->config.id), kRead, {reg::kPosition, reg::kStatusLength});
            if (r) take_status(*s, *r, now_ns);
        }
    }
}

void FeetechBus::run() {
    // Before everything that is not realtime (a burst of logins and picture copying on r1 held this
    // thread up until all six servos counted as lost), after the control loop and the interrupts'
    // threads (50), which bring the bytes it waits for. Without the privilege it runs as it is.
    if (options_.priority > 0) rt::setup_thread({.cpu = -1, .priority = options_.priority});
    const auto period = std::chrono::microseconds(options_.period_us);
    auto next = std::chrono::steady_clock::now();
    while (!stop_) {
        exchange(mono_ns());
        next += period;
        const auto now = std::chrono::steady_clock::now();
        if (next < now) next = now;
        std::this_thread::sleep_until(next);
    }
}

std::shared_ptr<FeetechBus> open_bus(const std::string& path, int baud, std::vector<ServoConfig> servos) {
    return std::make_shared<FeetechBus>(open_serial(path, baud), std::move(servos));
}

// --- Motor -----------------------------------------------------------------------------------

FeetechMotor::FeetechMotor(const std::string& name, std::shared_ptr<FeetechBus> bus, int id) : bus_(std::move(bus)) {
    const int slot = bus_->slot_of(id);
    if (slot < 0) throw std::runtime_error("feetech: servo id " + std::to_string(id) + " is not on the bus");
    slot_ = static_cast<size_t>(slot);
    name_ = name;
    dev_path_ = "feetech";
    board_name_ = "feetech sts";
    messages_version_ = MOTOR_MESSAGES_VERSION;
    motor_txt_ = std::make_unique<SimulatedTextFile>();
    // Something the library can poll: always readable; read() says whether there is news.
    fd_ = ::open("/dev/zero", O_RDONLY | O_CLOEXEC);
    fd_flags_ = 0;
}

FeetechMotor::~FeetechMotor() {
    bus_->command(slot_, false, 0, mono_ns());
}

ssize_t FeetechMotor::write() {
    const MotorCommand& c = command_;
    mode_ = c.mode_desired;
    host_timestamp_ = c.host_timestamp;
    mode_ok_ = true;
    bool torque = false;
    float q = 0;
    switch (c.mode_desired) {
        case POSITION:
            torque = true;
            q = c.position_desired;
            break;
        case STATE:
            torque = c.state.kp > 0;
            q = c.state.position_desired;
            break;
        case CLEAR_FAULTS:
            bus_->clear_fault(slot_);
            break;
        case OPEN:
        case DAMPED:
            break;
        default:
            mode_ok_ = false;  // velocity, current, ...: not something a position servo does
            break;
    }
    bus_->command(slot_, torque, q, mono_ns());
    return sizeof(command_);
}

ssize_t FeetechMotor::read() {
    FeetechBus::Snapshot s;
    if (!bus_->snapshot(slot_, mono_ns(), s)) {
        errno = EAGAIN;
        return -1;
    }
    status_ = MotorStatus{};
    status_.mcu_timestamp = static_cast<uint32_t>(s.time_ns / 1000);
    status_.host_timestamp_received = host_timestamp_;
    status_.motor_position = s.position;
    status_.joint_position = s.position;
    status_.motor_velocity = s.velocity;
    status_.joint_velocity = s.velocity;
    status_.iq = s.current;
    const bool fault = s.fault || !mode_ok_;
    status_.flags.mode = fault ? static_cast<uint8_t>(FAULT) : mode_;
    MotorError& e = status_.flags.error;
    e.bus_voltage_low = (s.error & err::kVoltage) != 0;
    e.motor_encoder = (s.error & err::kAngle) != 0;
    e.motor_temperature = (s.error & err::kOverheat) != 0;
    e.motor_overcurrent = (s.error & err::kOvercurrent) != 0;
    e.driver_fault = (s.error & err::kOverload) != 0;
    e.invalid_command = !mode_ok_;
    e.fault = fault;
    status_.rr_data.type = FLOAT;
    status_.rr_data.index = (rr_++ & 1) ? BUS_VOLTAGE_INDEX : MOTOR_TEMPERATURE_INDEX;
    status_.rr_data.data = status_.rr_data.index == BUS_VOLTAGE_INDEX ? s.voltage : s.temperature;
    return sizeof(status_);
}

}  // namespace obot::actuator::feetech
