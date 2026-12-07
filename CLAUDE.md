I want you to help me define the plan for a quite significant task.

Let us do this step by step and chart a plan before doing some significant work. 
By working step by step, on my instructions, on some specific question you may pull the tooling and env you may require,
that is, python with a few basic scientific and applied maths packages (numpy, scipy, sklearn, ...), and fetch existing packages,
mostly to re-code them from scratch at times for our particular usage here, and to own the stack that we will build on.

The idea is to try and start assembling a few elementary bricks, discussing possiblities and limitations, before architecturing a larger plan
and potentially handing over some smaller chunk of work (properly defined, through correct specs) to sub-agents and possibly orchestrating work via
a swarm approach. The first milestone is, after checking via discussion and low-level testing on the core elements, to draft a full a detailed plan / specs.

Just to get some very large grounding on the context. Here is what I want us to work on : 
Try and set up code, from the bottom up (re-coding but taking inspiration on existing software), a simple (hopefully) toy example yet sufficiently 
representative of FE (Finite Elements) computation on fluid dynamics problem, the one I have in mind is the Von Karman flow / example. If we manage to 
reproduce, and own the whole stack on the mathematical and numerical side (meshing, numerical scheme for resolution, modeling (Navier-Stokes? simplified RANS simulation? or 
other problem formulation we might discuss)), I'd like to wrap the FE core into UQ (uncertainty quantification), which would allow the ability to change : geometry / dimension of the elements
included in the toy problem, fluid characteristics, forcing / input field, domain boundary conditions, etc, and then the UQ analysis with that (surrogate modeling over fields, sensitivity analysis,
bayesian calibration, ...).

The first "stress-test" is to discuss the requirement in terms of maths on what could escalate rapidly (meshing, numerics, necessary compute power / budget, ...), to target our approach
forward accordingly.
