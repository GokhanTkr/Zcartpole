# Scope and limits

This is a simulation and planning library for serial cart pendulums (`ZNCartPole`) and 3D rotary Furuta pendulums (`ZNFuruta`). It uses a rigid-link model with tip and rod masses, rod inertia (plus optional link axial inertia for Furuta), joint damping, viscous base friction, and smoothed Coulomb base friction. The actuator may be a command-to-effort transfer function, state-space system, first-order lag, or an optional DC motor model.

The nominal swing-up optimizer enforces sampled rail or optional arm-angle bounds and force or torque limits. It does not put the full actuator, command saturation, or delay inside the optimization. The closed-loop simulation includes the selected actuator model and checks the rail or arm limit when configured. A valid nominal plan may fail in closed loop. IPOPT finds a local solution, if any.

The rail (or optional Furuta arm limit `phi_max`) is a hard stop for the run: simulation ends at the first detected crossing, without an impact model. There is no static sticking, backlash, flexible-link motion, sensor noise, temperature, battery, or safety controller. Force and torque transfer functions are linear models used with separate limits; they should only be used over a suitable operating range.

The bundled values and GIFs are illustrative, not validation against
hardware. Tests check software behavior and some equivalence with older
two- and three-link code. They do not certify physical accuracy. Compare
your inputs and outputs with measurements when making an engineering
decision.
