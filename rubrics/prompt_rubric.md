# Prompt rubric (v1: ABCD plus video-model research; the prompt-judge owner may replace this)

Score each criterion 1-10. The criterion names below become the keys in the judge's `scores` object. The harness also runs free rule checks (`src/noslop/critic.py`) and subtracts a penalty per broken rule, so this rubric focuses on judgement.

- **attract**: Do the first 2 seconds grab attention with a surprising image, tight framing and a sound cue from frame one? A slow establishing shot or a quiet, ordinary opener scores low.
- **brand**: Is the product clearly on screen within 2 seconds *and doing its real job* (not acting as a magic remote or a prop)? Is there a natural see-and-say moment?
- **connect**: Does it make the viewer feel something (humour, delight, tension, warmth)? Polish doesn't rescue a flat idea.
- **originality**: Would this stand out against the median AI ad? Anything on, or close to, the brief read's banned obvious ideas scores 3 or lower.
- **renderability**: Can current video models execute it? Look for one subject, one action (or at most 3 timed beats), one simple camera move, a visible consequence, no text to render, and coherent physics. Fiddly small contacts (pecks, single-finger pad presses) and many moving parts score low.
- **specificity**: Is it concrete and photographable (named light source, 3-5 colours, real props), with no hype adjectives?
- **payoff**: Does the last frame land something memorable, with clean space for the end card?
