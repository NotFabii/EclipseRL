# Accuracy

The reference is the game itself. 306 short scenes were recorded in Rocket League at 120 Hz through RLBot v5, in private
offline matches with two scripted cars. To compare, the simulator gets the first tick of a recording and after that only
the recorded controls. Everything that follows is its own prediction.

## Result

Distance between simulator and game for the worst of ball and both cars, in Unreal units. A car is about 118 uu long. Each
cell shows the median and, after the slash, the value that 90% of the recordings stay below.

After 1 second:

| Scenes | Recordings | EclipseRL | v2.0.0 | RocketSim 2.2.1 |
|---|---:|---:|---:|---:|
| Driving, jumps, flips, landing | 34 | 0.08 / 0.3 | 0.19 / 3.0 | 3.33 / 6.6 |
| Car and ball | 32 | 0.24 / 1.4 | 0.33 / 42.6 | 1.13 / 41.0 |
| Ball alone | 19 | 0.15 / 0.5 | 0.65 / 9.6 | 0.65 / 9.6 |
| Car on its roof | 22 | 0.87 / 6.4 | 21.05 / 99.0 | 21.01 / 99.0 |
| Cars hitting cars | 95 | 0.21 / 3.5 | 4.93 / 260.2 | 22.28 / 283.1 |
| Random controls | 8 | 0.30 / 0.8 | 4.23 / 8.9 | 15.55 / 20.9 |
| The five other bodies | 96 | 0.10 / 1.1 | 0.36 / 4.4 | not measured |

Recordings shorter than a second count with their last tick.

Please keep in mind:

- The rules below were found with these same recordings, so scenes outside of them can be worse. The five other bodies
  were recorded after all rules but the last one had been settled.
- Contacts multiply small differences. In 79% of the recordings the simulator stays within 2 uu until the end, which
  is 0.3 to 4 seconds away. In the others it drifts away after some contact.

**Demolitions** were recorded separately: 116 crashes at about supersonic speed, on the ground and in the air. In 113 of them the
right cars are demolished within the 2 ticks between two recorded positions. Before these rules were corrected it was 97.

## What was measured

EclipseRL follows the game in these points, where RocketSim, version 2.0.0 or both did something else:

- **Order of a tick:** jump, flip, air control and the sticking force use the wheel contacts of the previous tick. The wheels
  are updated after that.
- **Boost in the air** accelerates like boost on the ground (991.7 uu/s²). Holding it also counts as full throttle, which
  adds 66.7 uu/s².
- **Flips:** yaw, roll and damping stay active during a flip, only pitch is locked.
- **Wheels:** the engine and brakes see the velocity before the suspension pushes, sideways grip the one after it. A ball or
  car under a wheel counts as standing still for grip.
- **Suspension:** front and back forces add up to 90 and are split so that their torques cancel. This one rule fits all six
  bodies.
- **Contact points** between a car and the arena or another car are kept for the next tick. A car lying on its roof rests on
  several corners instead of one.
- **Auto-flip** (jumping from the roof) sets the spin to its maximum at once.
- **Bumps** fire after the contact solver when a car-car manifold applies a normal impulse, using the contact normal and
  position together with the 40 uu forward check and start-of-tick velocities. The same pair cannot bump again for 30 ticks.
- **Demolitions:** a car stays supersonic for up to a second after it drops below 2200 uu/s, as long as it keeps 2100. The
  second begins at the drop, not when the car became supersonic. A demolition requires supersonic forward velocity along the
  attacker's nose (`>= 2100 uu/s`). Two supersonic cars that hit each other head-on are both demolished. A demolished car
  keeps its last position and velocity, has no boost, and is back after 360 ticks.
- **Ball bounces** have no minimum speed, normalize averaged multi-triangle arena normals, merge nearby manifold points, and
  keep a resting ball asleep on walls/ramps until woken by contact.

## Known differences

- Which corner touches first when a car lands on its roof or almost level is sometimes different.
- When a supersonic car only grazes another one, the game sometimes bumps it instead: 3 of the 116 crashes.
- Wheel-on-car tangential friction is still simplified (affects mid-air wheel-on-car grazes like `bump_air`).
- Not compared with the game: boost pads, demolitions within a team, and more than two cars.

## Test

`tests/test_accuracy.py` replays all recordings on your GPU and fails if the simulator leaves the game earlier than it does
today. The recordings are in `tests/data/real_game.npz`: start state, controls of every tick, and positions every 10 ticks.

The same file checks the demolitions with `tests/data/real_demos.npz`.

`tools/parity` compares the physics core with RocketSim instead. Differences are expected there.
