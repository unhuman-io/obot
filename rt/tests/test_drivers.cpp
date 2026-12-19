// Joint space <-> the firmware's messages, and the simulated motors that stand in for real
// ones behind motor-realtime's Motor and MotorManager.
#include "doctest.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include <motor_manager.h>

#include "obot/actuator/obot_driver.h"
#include "obot/sim/devices.h"

using namespace obot;
using actuator::DriveCommand;
using actuator::ObotDriver;
using ipc::JointMode;

TEST_CASE("obot driver: joint units are converted to motor units") {
    actuator::ObotDriverConfig cfg;
    cfg.transmission.gear_ratio = 10;
    cfg.transmission.torque_constant = 0.1f;
    cfg.transmission.direction = -1;
    cfg.transmission.zero_offset = 0.5f;
    ObotDriver d(cfg);
    MotorCommand mc;

    d.fill(DriveCommand{}, 77, mc);  // nothing asked: idle, which is DAMPED unless configured open
    CHECK(mc.host_timestamp == 77);
    CHECK(mc.mode_desired == DAMPED);

    DriveCommand c;
    c.mode = JointMode::Impedance;
    c.q = 1.0f;
    c.qd = 2.0f;
    c.kp = 100.0f;  // N m / rad at the joint
    c.kd = 4.0f;
    c.tau = 3.0f;
    d.fill(c, 0, mc);
    CHECK(mc.mode_desired == STATE);
    CHECK(mc.state.position_desired == doctest::Approx(-10.0f * 1.5f));
    CHECK(mc.state.velocity_desired == doctest::Approx(-20.0f));
    // 1 rad of joint error is 10 rad of motor error and must produce 100 N m at the joint
    // = 10 N m at the motor = 100 A: kp = 10 A per motor rad.
    CHECK(mc.state.kp == doctest::Approx(10.0f));
    CHECK(mc.state.kd == doctest::Approx(0.4f));
    CHECK(mc.state.current_desired == doctest::Approx(-3.0f));

    c.mode = JointMode::Torque;
    d.fill(c, 0, mc);
    CHECK(mc.mode_desired == CURRENT);
    CHECK(mc.current_desired == doctest::Approx(-3.0f));

    c.mode = JointMode::Velocity;
    d.fill(c, 0, mc);
    CHECK(mc.mode_desired == VELOCITY);
    CHECK(mc.velocity_desired == doctest::Approx(-20.0f));

    c.clear_faults = true;
    d.fill(c, 0, mc);
    CHECK(mc.mode_desired == CLEAR_FAULTS);

    cfg.idle_damped = false;
    ObotDriver(cfg).fill(DriveCommand{}, 0, mc);
    CHECK(mc.mode_desired == OPEN);
}

TEST_CASE("obot driver: status is converted back to joint units") {
    actuator::ObotDriverConfig cfg;
    cfg.transmission.gear_ratio = 10;
    cfg.transmission.torque_constant = 0.1f;
    cfg.transmission.direction = -1;
    cfg.transmission.zero_offset = 0.5f;
    ObotDriver d(cfg);

    MotorStatus ms{};
    ms.motor_position = -15.0f;
    ms.motor_velocity = -20.0f;
    ms.iq = -3.0f;
    ms.flags.mode = STATE;
    ms.rr_data.index = BUS_VOLTAGE_INDEX;
    ms.rr_data.type = FLOAT;
    ms.rr_data.data = 47.5f;
    d.on_status(ms, 1000);
    CHECK(d.status().q == doctest::Approx(1.0f));
    CHECK(d.status().qd == doctest::Approx(2.0f));
    CHECK(d.status().tau == doctest::Approx(3.0f));
    CHECK(d.status().bus_voltage == doctest::Approx(47.5f));
    CHECK(std::isnan(d.status().temperature));
    CHECK_FALSE(d.status().fault);
    CHECK(d.status().rx_count == 1);
    CHECK(d.status().rx_time_ns == 1000);

    ms.flags.error.all = ERROR_MASK_MOTOR_ENCODER | 0x80000000u;
    ms.rr_data.index = MOTOR_TEMPERATURE_INDEX;
    ms.rr_data.data = 55.0f;
    d.on_status(ms, 2000);
    CHECK(d.status().fault);
    CHECK(d.status().error == (ERROR_MASK_MOTOR_ENCODER | 0x80000000u));
    CHECK(d.status().temperature == doctest::Approx(55.0f));
    CHECK(d.status().bus_voltage == doctest::Approx(47.5f));  // kept from the earlier status
}

TEST_CASE("obot driver: position through the drive's own controller, velocity from its position") {
    actuator::ObotDriverConfig cfg;
    cfg.transmission.gear_ratio = 6;
    cfg.transmission.torque_constant = 0.1f;
    cfg.transmission.direction = -1;
    cfg.transmission.zero_offset = 0.5f;
    cfg.drive_position = true;
    cfg.velocity_filter_hz = 30;
    ObotDriver d(cfg);
    MotorCommand mc;
    DriveCommand c;
    c.mode = JointMode::Position;
    c.q = 1.0f;
    c.qd = 2.0f;
    c.kp = 100.0f;  // the drive has its own
    d.fill(c, 5, mc);
    CHECK(mc.mode_desired == POSITION);
    CHECK(mc.position_desired == doctest::Approx(-9.0f));
    CHECK(mc.velocity_desired == doctest::Approx(-12.0f));
    CHECK(mc.current_desired == 0.0f);

    // At standstill with a reported velocity of encoder steps, then at a constant 1 rad/s.
    MotorStatus ms{};
    ms.motor_position = -6.0f;
    for (int i = 1; i <= 100; ++i) {
        ms.motor_velocity = i % 2 ? 14.4f : -14.4f;
        d.on_status(ms, i * 1'000'000);
        CHECK(d.status().qd == 0.0f);
    }
    for (int i = 101; i <= 200; ++i) {
        ms.motor_position -= 0.006f;
        d.on_status(ms, i * 1'000'000);
    }
    CHECK(d.status().qd == doctest::Approx(1.0f).epsilon(0.01));
    const float before = d.status().qd;
    d.on_status(ms, 200 * 1'000'000);  // the same instant again: no division by zero
    CHECK(d.status().qd == before);
}

TEST_CASE("obot driver: impedance through a position servo, by moving its goal") {
    actuator::ObotDriverConfig cfg;
    cfg.drive_position = true;
    cfg.drive_stiffness = 10.0f;  // N m / rad
    cfg.drive_tau_max = 1.0f;
    cfg.transmission.zero_offset = 0.1f;
    ObotDriver d(cfg);
    MotorCommand mc;
    DriveCommand c;
    c.mode = JointMode::Impedance;
    c.q = 0.5f;
    c.kp = 2.0f;
    c.kd = 0.1f;
    c.tau = 0.05f;
    d.fill(c, 1, mc);  // no status yet: the goal is the target, as in Position
    CHECK(mc.mode_desired == POSITION);
    CHECK(mc.position_desired == doctest::Approx(0.6f));

    MotorStatus ms{};
    ms.motor_position = 0.4f + 0.1f;  // q = 0.4 after the zero offset
    ms.motor_velocity = 0.2f;
    d.on_status(ms, 1'000'000);
    REQUIRE(d.status().q == doctest::Approx(0.4f));
    d.fill(c, 2, mc);
    // tau = kp (q - q_meas) + kd (qd - qd_meas) + tau_ff; goal = q_meas + tau / stiffness
    const float tau = 2.0f * 0.1f + 0.1f * (0.0f - d.status().qd) + 0.05f;
    CHECK(mc.position_desired == doctest::Approx(0.4f + tau / 10.0f + 0.1f));

    c.q = 3.0f;  // far away: the torque is clamped to drive_tau_max
    d.fill(c, 3, mc);
    CHECK(mc.position_desired == doctest::Approx(0.4f + 0.1f + 0.1f));

    c.mode = JointMode::Position;  // Position is unchanged: straight to the target
    d.fill(c, 4, mc);
    CHECK(mc.position_desired == doctest::Approx(3.1f));
}

TEST_CASE("simulated motors behave like real ones to motor-realtime's manager") {
    sim::ObotDeviceParams p;
    auto a = std::make_shared<sim::SimMotor>("a", p);
    auto b = std::make_shared<sim::SimMotor>("b", p);
    MotorManager manager;
    manager.set_motors({a, b});
    manager.set_throw_on_error(false);
    for (auto& m : manager.motors()) {
        m->set_cmd_status_req();
        m->set_nonblock();
    }
    CHECK(manager.motors()[1]->name() == "b");

    manager.read();  // nothing was asked yet
    CHECK_FALSE(manager.get_status_fresh()[0]);
    CHECK_FALSE(manager.get_status_fresh()[1]);

    manager.commands()[0].mode_desired = CURRENT;
    manager.commands()[0].current_desired = 2.0f;
    manager.commands()[0].host_timestamp = 1;
    manager.commands()[1].mode_desired = DAMPED;
    manager.commands()[1].host_timestamp = 1;
    manager.write_saved_commands();
    a->step(0.001f);
    b->step(0.001f);
    CHECK(manager.multipoll(100'000) == 2);  // simulated motors have answered already: does not wait
    manager.read();
    CHECK(manager.get_status_fresh()[0]);
    CHECK(manager.get_status_fresh()[1]);
    CHECK(manager.get_statuses()[0].host_timestamp_received == 1);
    CHECK(a->device().mode() == CURRENT);
    CHECK(b->device().mode() == DAMPED);

    // Reading again without a new answer: the old status is still there, but not fresh.
    manager.read();
    CHECK_FALSE(manager.get_status_fresh()[0]);
    CHECK(manager.get_statuses()[0].host_timestamp_received == 1);

    // A motor that cannot be written to does not keep the other from being commanded.
    a->fail_writes(1);
    manager.commands()[0].host_timestamp = 2;
    manager.commands()[1].host_timestamp = 2;
    manager.write_saved_commands();
    CHECK(manager.get_write_error_count()[0] == 1);
    CHECK(manager.get_write_error_count()[1] == 0);
    manager.read();
    CHECK_FALSE(manager.get_status_fresh()[0]);
    CHECK(manager.get_status_fresh()[1]);
    CHECK(b->device().last_host_timestamp() == 2);
    CHECK(a->device().last_host_timestamp() == 1);

    // A drive without power: the command is "sent", nothing comes back.
    b->set_powered(false);
    manager.commands()[1].host_timestamp = 3;
    manager.write_saved_commands();
    CHECK(manager.get_write_error_count()[1] == 0);
    manager.read();
    CHECK_FALSE(manager.get_status_fresh()[1]);
}

namespace {
// As a board with firmware built for another major version of the messages reports itself.
class OldFirmware : public sim::SimMotor {
 public:
    OldFirmware() : SimMotor("old", sim::ObotDeviceParams{}) { messages_version_ = "3.1"; }
};
}  // namespace

TEST_CASE("firmware that speaks another messages version is refused") {
    MotorManager manager;
    CHECK_THROWS_WITH(manager.set_motors({std::make_shared<OldFirmware>()}), doctest::Contains("version"));
}

TEST_CASE("simulated actuator: host timeout faults it, clear faults recovers") {
    sim::ObotDeviceParams p;
    p.host_timeout_s = 0.02f;
    sim::SimMotor motor("m", p);
    sim::ObotDeviceSim& device = motor.device();
    ObotDriver d(actuator::ObotDriverConfig{});

    uint32_t count = 0;
    const auto cycle = [&](const DriveCommand& c, bool send) {
        if (send) {
            d.fill(c, ++count, *motor.command());
            motor.write();
        }
        motor.step(0.001f);
        if (motor.read() > 0) d.on_status(*motor.status(), 0);
    };

    DriveCommand c;
    c.mode = JointMode::Torque;
    c.tau = 0.5f;
    for (int i = 0; i < 10; ++i) cycle(c, true);
    CHECK(device.mode() == CURRENT);
    CHECK_FALSE(d.status().fault);

    for (int i = 0; i < 40; ++i) cycle(c, false);  // host goes quiet
    CHECK(device.safe_mode());
    cycle(c, true);  // commands are ignored while faulted
    CHECK(d.status().fault);
    CHECK((d.status().error & ERROR_MASK_SEQUENCE) != 0);
    CHECK(device.mode() == DAMPED);

    c.clear_faults = true;
    cycle(c, true);
    c.clear_faults = false;
    for (int i = 0; i < 3; ++i) cycle(c, true);
    CHECK_FALSE(device.safe_mode());
    CHECK_FALSE(d.status().fault);
    CHECK(device.mode() == CURRENT);
}
