"""Body-derived motion construction: no demonstrations, no training, no per-body tuning.

  servo    joint targets -> commands for ANY actuator type (position / torque / velocity), gains from the body's own inertia
  ik       damped-least-squares inverse kinematics on a derived chain (position + optional axis alignment)
  traj     minimum-jerk joint-space segments, a Plan of timed waypoints
  aerial   thrust allocation derived from the actuator geometry + a geometric attitude/position controller
  wheeled  differential-drive kinematics derived from the wheel geoms + a go-to-goal controller
  stance   posture hold on the support contacts (legged bodies)
Every gain is a function of a declared natural frequency and damping ratio and of the model's mass matrix, so the same
constructor works on every body; nothing here names a robot or a joint."""
