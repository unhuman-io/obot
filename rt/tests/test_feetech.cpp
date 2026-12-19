// Feetech STS servos: the protocol, the bus thread's exchange and the Motor that obot-rtd
// sees, against servos simulated behind the Link.
#include "doctest.h"

#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <thread>

#include "obot/actuator/feetech.h"
#include "obot/robot/config.h"

using namespace obot;
using namespace obot::actuator::feetech;

namespace {

int64_t mono_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Servos as the STS3215 answers, on one line. `answer_sync_read` false: like servos
// without SYNC READ, which leave it unanswered.
struct FakeServos {
    struct Servo {
        uint8_t mem[256]{};
        uint8_t error = 0;
        int writes = 0;
    };
    std::map<int, Servo> servos;
    std::mutex mu;  // the bus thread and the test both look
    bool answer_sync_read = true;
    std::vector<uint8_t> out;
    int sync_writes = 0;

    void add(int id, int position, int min = 0, int max = 4095) {
        Servo& s = servos[id];
        set16(s, reg::kMinLimit, min);
        set16(s, reg::kMaxLimit, max);
        set16(s, reg::kPosition, position);
        s.mem[62] = 120;  // 12.0 V
        s.mem[63] = 31;   // deg C
    }
    static void set16(Servo& s, int addr, int v) {
        s.mem[addr] = static_cast<uint8_t>(v & 0xFF);
        s.mem[addr + 1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    }
    static int get16(const Servo& s, int addr) { return s.mem[addr] | (s.mem[addr + 1] << 8); }
    int goal(int id) {
        std::lock_guard l(mu);
        return get16(servos[id], reg::kGoal);
    }
    bool torque(int id) {
        std::lock_guard l(mu);
        return servos[id].mem[reg::kTorqueEnable] != 0;
    }

    void reply(int id, uint8_t error, const std::vector<uint8_t>& params) {
        std::vector<uint8_t> body{static_cast<uint8_t>(id), static_cast<uint8_t>(params.size() + 2), error};
        body.insert(body.end(), params.begin(), params.end());
        unsigned sum = 0;
        for (uint8_t b : body) sum += b;
        out.push_back(0xFF);
        out.push_back(0xFF);
        out.insert(out.end(), body.begin(), body.end());
        out.push_back(static_cast<uint8_t>(~sum & 0xFF));
    }

    void on_packet(const std::vector<uint8_t>& p) {
        const int id = p[2];
        const uint8_t instruction = p[4];
        const std::vector<uint8_t> params(p.begin() + 5, p.end() - 1);
        if (instruction == kSyncWrite) {
            ++sync_writes;
            const int addr = params[0], size = params[1];
            for (size_t i = 2; i + static_cast<size_t>(size) < params.size() + 1; i += static_cast<size_t>(size) + 1) {
                auto it = servos.find(params[i]);
                if (it == servos.end()) continue;
                for (int k = 0; k < size; ++k) it->second.mem[addr + k] = params[i + 1 + static_cast<size_t>(k)];
            }
            return;
        }
        if (instruction == kSyncRead) {
            if (!answer_sync_read) return;
            const int addr = params[0], size = params[1];
            for (size_t i = 2; i < params.size(); ++i) {
                auto it = servos.find(params[i]);
                if (it == servos.end()) continue;
                reply(params[i], it->second.error,
                      std::vector<uint8_t>(it->second.mem + addr, it->second.mem + addr + size));
            }
            return;
        }
        auto it = servos.find(id);
        if (it == servos.end()) return;
        Servo& s = it->second;
        if (instruction == kPing) reply(id, s.error, {});
        if (instruction == kRead)
            reply(id, s.error, std::vector<uint8_t>(s.mem + params[0], s.mem + params[0] + params[1]));
        if (instruction == kWrite) {
            for (size_t k = 1; k < params.size(); ++k) s.mem[params[0] + k - 1] = params[k];
            ++s.writes;
            reply(id, s.error, {});
        }
    }
};

class FakeLink : public Link {
 public:
    explicit FakeLink(std::shared_ptr<FakeServos> s) : s_(std::move(s)) {}
    void write(const std::vector<uint8_t>& bytes) override {
        std::lock_guard l(s_->mu);
        s_->on_packet(bytes);
    }
    std::vector<uint8_t> read(int) override {
        std::lock_guard l(s_->mu);
        std::vector<uint8_t> o;
        o.swap(s_->out);
        return o;
    }
    void drain() override {
        std::lock_guard l(s_->mu);
        s_->out.clear();
    }

 private:
    std::shared_ptr<FakeServos> s_;
};

BusOptions manual() {
    BusOptions o;
    o.period_us = 0;  // no thread: the test calls exchange()
    o.reply_timeout_us = 200;
    return o;
}

}  // namespace

TEST_CASE("feetech: packets and their checksum") {
    // Ping of id 1, the example of the STS manual: FF FF 01 02 01 FB.
    CHECK(packet(1, kPing) == std::vector<uint8_t>{0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB});
    Parser p;
    const std::vector<uint8_t> junk{0x00, 0xFF, 0x13};
    p.feed(junk.data(), junk.size());
    const std::vector<uint8_t> good{0xFF, 0xFF, 0x01, 0x04, 0x00, 0x34, 0x12, 0xB4};
    std::vector<uint8_t> bad = good;
    bad[5] ^= 1;  // a flipped bit: the checksum no longer fits
    p.feed(bad.data(), bad.size());
    p.feed(good.data(), good.size());
    auto r = p.next();
    REQUIRE(r);
    CHECK(r->id == 1);
    CHECK(r->params == std::vector<uint8_t>{0x34, 0x12});
    CHECK_FALSE(p.next());
}

TEST_CASE("feetech: units") {
    CHECK(steps_to_rad(kMiddle) == 0.0f);
    CHECK(steps_to_rad(kMiddle + 1024) == doctest::Approx(M_PI / 2));
    CHECK(rad_to_steps(-static_cast<float>(M_PI) / 2) == kMiddle - 1024);
    CHECK(sign_magnitude(0x0405, 10) == -5);
    CHECK(sign_magnitude(0x0005, 10) == 5);
}

TEST_CASE("feetech: a missing servo is named") {
    auto s = std::make_shared<FakeServos>();
    s->add(1, 2048);
    CHECK_THROWS_WITH_AS(FeetechBus(std::make_unique<FakeLink>(s), {{1, 0.5f}, {4, 0.5f}}, manual()),
                         "feetech: no answer from servo id 4", std::runtime_error);
}

TEST_CASE("feetech: torque on, goals, statuses and the torque limit") {
    auto s = std::make_shared<FakeServos>();
    s->add(1, 2048, 700, 3400);
    s->add(2, 1000);
    FeetechBus bus(std::make_unique<FakeLink>(s), {{1, 0.4f}, {2, 0.5f}}, manual());
    CHECK(FakeServos::get16(s->servos[1], reg::kTorqueLimit) == 400);
    CHECK_FALSE(s->torque(1));

    FeetechBus::Snapshot snap;
    int64_t now = mono_ns();
    CHECK_FALSE(bus.snapshot(0, now, snap));  // nothing read yet
    bus.exchange(now);
    REQUIRE(bus.snapshot(1, now, snap));
    CHECK(snap.position == doctest::Approx(steps_to_rad(1000)));
    CHECK(snap.voltage == doctest::Approx(12.0f));
    CHECK(snap.temperature == 31);
    CHECK_FALSE(snap.torque);

    // Joint 1 holds 0.5 rad; the goal is kept within the servo's own limits.
    bus.command(0, true, 0.5f, now);
    bus.command(1, false, 0, now);
    bus.exchange(now);
    CHECK(s->torque(1));
    CHECK_FALSE(s->torque(2));
    CHECK(s->goal(1) == rad_to_steps(0.5f));
    bus.command(0, true, 3.0f, now);
    bus.exchange(now);
    CHECK(s->goal(1) == 3400);
    CHECK(s->sync_writes >= 2);

    // A status older than stale_after_ns is not handed out.
    CHECK(bus.snapshot(0, now + 60'000'000, snap));  // a short silence is sat out
    CHECK_FALSE(bus.snapshot(0, now + 160'000'000, snap));

    // Commands stop: torque off and latched until cleared.
    bus.exchange(now + 300'000'000);
    CHECK_FALSE(s->torque(1));
    REQUIRE(bus.snapshot(0, now + 300'000'000, snap));
    CHECK(snap.fault);
    now += 400'000'000;
    bus.command(0, true, 0.0f, now);
    bus.exchange(now);
    CHECK_FALSE(s->torque(1));
    bus.clear_fault(0);
    bus.exchange(now);
    CHECK(s->torque(1));

    // An overload reported by the servo latches a fault and takes the torque off.
    s->servos[1].error = err::kOverload;
    bus.exchange(now);
    bus.exchange(now);
    REQUIRE(bus.snapshot(0, now, snap));
    CHECK(snap.fault);
    CHECK_FALSE(s->torque(1));
}

TEST_CASE("feetech: one wrong temperature is not believed, a lasting one is") {
    auto s = std::make_shared<FakeServos>();
    s->add(1, 2048);
    FeetechBus bus(std::make_unique<FakeLink>(s), {{1, 0.5f}}, manual());
    const int64_t now = mono_ns();
    FeetechBus::Snapshot snap;
    bus.exchange(now);
    s->servos[1].mem[63] = 90;
    bus.exchange(now);
    REQUIRE(bus.snapshot(0, now, snap));
    CHECK(snap.temperature == 32);
    s->servos[1].mem[63] = 31;
    bus.exchange(now);
    REQUIRE(bus.snapshot(0, now, snap));
    CHECK(snap.temperature == 31);
    s->servos[1].mem[63] = 90;
    for (int i = 0; i < 60; ++i) bus.exchange(now);
    REQUIRE(bus.snapshot(0, now, snap));
    CHECK(snap.temperature == 90);
}

TEST_CASE("feetech: servos without SYNC READ are read one by one") {
    auto s = std::make_shared<FakeServos>();
    s->answer_sync_read = false;
    s->add(3, 3000);
    FeetechBus bus(std::make_unique<FakeLink>(s), {{3, 0.5f}}, manual());
    const int64_t now = mono_ns();
    bus.exchange(now);
    bus.exchange(now);
    FeetechBus::Snapshot snap;
    REQUIRE(bus.snapshot(0, now, snap));
    CHECK(snap.position == doctest::Approx(steps_to_rad(3000)));
}

TEST_CASE("feetech: the Motor speaks the firmware's messages") {
    auto s = std::make_shared<FakeServos>();
    s->add(5, 2048 + 512);
    BusOptions o;
    o.period_us = 1000;  // with its thread, as in obot-rtd
    o.reply_timeout_us = 200;
    auto bus = std::make_shared<FeetechBus>(std::make_unique<FakeLink>(s), std::vector<ServoConfig>{{5, 0.5f}}, o);
    FeetechMotor m("wrist_roll", bus, 5);
    CHECK_THROWS_AS(FeetechMotor("x", bus, 9), std::runtime_error);

    *m.command() = MotorCommand{};
    m.command()->mode_desired = POSITION;
    m.command()->position_desired = -0.25f;
    m.command()->host_timestamp = 42;
    m.write();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(m.read() > 0);
    const MotorStatus& st = *m.status();
    CHECK(st.motor_position == doctest::Approx(M_PI / 4));
    CHECK(st.host_timestamp_received == 42);
    CHECK(st.flags.mode == POSITION);
    CHECK_FALSE(st.flags.error.fault);
    CHECK(s->goal(5) == rad_to_steps(-0.25f));
    CHECK(s->torque(5));

    // Velocity is not something a position servo does: FAULT, torque off.
    m.command()->mode_desired = VELOCITY;
    m.write();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(m.read() > 0);
    CHECK(m.status()->flags.mode == FAULT);
    CHECK_FALSE(s->torque(5));

    // STATE without stiffness (as obot-rtd's damped idle would send) does not hold a position.
    m.command()->mode_desired = STATE;
    m.command()->state.kp = 0;
    m.write();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_FALSE(s->torque(5));
}

TEST_CASE("feetech: configuration") {
    const std::string base = R"(
[[bus]]
name = "arm"
interface = "feetech:/dev/ttyACM0"

[[joint]]
name = "shoulder_pan"
bus = "arm"
driver = "feetech"
id = 1
position_controller = "drive"
torque_limit = 0.4
q_min = -1.8
q_max = 1.8
)";
    auto c = obot::robot::parse_config(base);
    REQUIRE(c.buses.size() == 1);
    CHECK(c.buses[0].feetech);
    CHECK(c.buses[0].serial == "/dev/ttyACM0");
    CHECK(c.buses[0].bitrate == 1'000'000);
    CHECK(c.joints[0].feetech);
    CHECK(c.joints[0].torque_limit == doctest::Approx(0.4f));
    CHECK(obot::robot::bus_loads(c)[0].load == 0);

    std::string no_drive = base;
    no_drive.replace(no_drive.find("position_controller = \"drive\"\n"), 30, "");
    CHECK_THROWS_AS(obot::robot::parse_config(no_drive), std::runtime_error);
    std::string obot_on_feetech = base;
    obot_on_feetech.replace(obot_on_feetech.find("driver = \"feetech\""), 18, "driver = \"obot\"");
    CHECK_THROWS_AS(obot::robot::parse_config(obot_on_feetech), std::runtime_error);
}
