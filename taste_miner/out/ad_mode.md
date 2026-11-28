# Ad modes: three ways to make the ad

Every run picks ONE mode, then picks a format from `format_library.json` that fits it.
The generator must fill the mode's template completely **before** making any assets. An empty or vague field means the idea isn't ready.
The judge checks the shared checks, then the mode's checks, then compares candidates using the mode's A-vs-B questions.

Across repeat runs on the same brief, rotate modes. Don't use the same mode twice in a row for one brief.

---

## Shared checks (every mode must pass all of these)

| # | Check | Fails if... |
|---|---|---|
| S1 | **First frame is a visual surprise** | It opens on a logo, title card, greeting, or a question |
| S2 | **One retellable twist** | A viewer couldn't describe the ad in one sentence ("it's the one where...") |
| S3 | **Product is the mechanism, not a mention** | You could swap in a competitor's product and the ad would still work |
| S4 | **Full payoff inside the clip** | It teases, withholds the reveal, or ends on "coming soon" |
| S5 | **Brand is clear by the end** | A viewer wouldn't know what was being promoted and why it matters |
| S6 | **Product looks right** | The product's shape, colours, logo or UI are invented or wrong (use real product images as reference) |
| S7 | **No generic copy** | Lines could fit any brand ('innovative', 'timeless', 'next level') |
| S8 | **Makeable by the pipeline** | Needs lip-synced dialogue, a real actor, a licensed song, or existing characters |
| S9 | **Sound carries meaning** | Silent, or music that ignores the cuts |
| S10 | **Length 15–30s** | Shorter than 10s or longer than 45s |

---

## Mode 1: Comedy

**What it is:** The ad makes people laugh, and the product causes or resolves the joke. The joke has to be about the product's real benefit, not stuck on top of it.

**Fits when:** The product has a quirk, an exaggerable benefit, or a culture around it. The brand's tone allows playfulness.

**Pick one comic engine:**
- **Exaggeration:** take the real benefit to an absurd extreme
- **Incongruity:** premium treatment for a trivial thing, or a trivial treatment for a serious thing
- **Escalation:** the same beat repeats three times, getting bigger, then flips
- **Deadpan:** absurd events treated completely seriously
- **Loophole:** a bold claim followed by a technically true undercut

**Fill-in template:**
```json
{
  "mode": "comedy",
  "premise": "one sentence: the situation and why it's funny",
  "comic_engine": "exaggeration | incongruity | escalation | deadpan | loophole",
  "true_benefit_being_joked_about": "the real product fact under the joke",
  "setup": "what the viewer believes at first (0-5s)",
  "escalation_beats": ["beat 1", "beat 2", "beat 3"],
  "turn": "the moment the joke flips or lands",
  "product_role": "how the product causes or resolves the joke",
  "button": "the final small extra laugh after the main punchline",
  "tone_limit": "what would make it cringe or off-brand, to avoid",
  "format_from_library": "e.g. Loophole punchline series / Premium craft on an absurd object"
}
```

**Mode checks:**
- C1: The joke depends on the product's real benefit. If the product is removed, the joke dies.
- C2: The comedy is visual, or in voiceover or on-screen text. It doesn't rely on characters delivering lip-synced dialogue.
- C3: The punchline lands at least 3 seconds before the end, leaving room for the button and the brand.
- C4: It doesn't punch down (no jokes at the expense of a group of people).

**Judge, A vs B:**
- Which one would someone actually send to a friend?
- In which one is the product the reason the joke works?
- Which joke is less predictable from the first 3 seconds?

---

## Mode 2: Hero problem-solver

**What it is:** One specific person (the stakeholder) has a concrete, visible problem. The product is the turning point. The viewer should recognise themselves in that person.

**Fits when:** The product solves a clear pain point (time, mess, stress, missed moments) for an identifiable kind of person.

**The stakeholder must be specific:** "a freelance designer on their fourth back-to-back client call" — not "busy professionals".

**Fill-in template:**
```json
{
  "mode": "hero_problem_solver",
  "stakeholder": "specific person: role + situation + one telling detail",
  "problem": "concrete and visible on screen, not abstract ('loses the client's key request in a messy meeting', not 'productivity')",
  "stakes": "what goes wrong for them if it isn't solved",
  "failed_workaround": "what they try first that doesn't work",
  "product_moment": "the single moment the product steps in, shown, not described",
  "after_state": "their world after: specific and visible",
  "proof_detail": "one real product feature that makes the solution believable",
  "emotional_payoff": "the one feeling the viewer is left with",
  "format_from_library": "e.g. Twist-mechanic mystery / One-trick demo, result first / Process-confession kinetic type"
}
```

**Mode checks:**
- H1: The stakeholder is specific enough that a viewer could say "that's me" or "that's my friend".
- H2: The problem is **shown** in the first 5 seconds, not explained in voiceover.
- H3: The product moment uses a real feature from the brief, not a vague promise.
- H4: The before and after are visibly different. You could tell them apart with the sound off.
- H5: There's no generic stock "frustrated person" acting. The problem has a telling, specific detail.

**Judge, A vs B:**
- Which stakeholder feels more like a real, specific person?
- In which one is the problem easier to understand without sound?
- In which one does the product's role feel more necessary to the solution?

---

## Mode 3: Object only

**What it is:** No people, or people only as tiny figures or hands. The product itself is the star: its design, texture, sound and motion. This is the easiest mode for AI video to do well.

**Fits when:** The product looks distinctive, has a signature feature, texture or sound, or has a strong design identity.

**Pick one object approach:**
- **Macro hero:** extreme close-ups of the defining feature in action
- **Product as the world:** the product at impossible scale, as a landscape or building with tiny figures
- **Transformation:** the object morphs, assembles or unfolds into its use
- **Sensory rhythm:** cuts and motion locked to the product's own sounds (clicks, pours, taps)
- **Absurd premium:** cinematic treatment of the object in an unexpected setting

**Fill-in template:**
```json
{
  "mode": "object_only",
  "hero_object": "the exact product and the one view of it that's most recognisable",
  "signature_feature": "the one feature the whole ad shows off",
  "object_approach": "macro_hero | product_as_world | transformation | sensory_rhythm | absurd_premium",
  "visual_world": "setting, palette, lighting, scale",
  "motion_language": "how things move: snappy, floating, mechanical, liquid",
  "sound_design": "the product's own sounds plus the music style; how they sync to cuts",
  "transformation_or_reveal": "what changes from first frame to last",
  "text_supers": "at most 3 short on-screen lines, or none",
  "format_from_library": "e.g. Defining-feature macro hero / Product as the world / Premium craft on an absurd object / UI choreography"
}
```

**Mode checks:**
- O1: The product is accurate in every shot, generated from real product images as reference.
- O2: There's a clear arc: something changes or is revealed. It isn't just pretty shots in a row.
- O3: Sound is part of the idea: product sounds or music drive the edit.
- O4: At most 3 short text lines. The visuals do the talking.
- O5: The signature feature is visible within the first 3 seconds.

**Judge, A vs B:**
- Which one makes the product itself more desirable?
- Which has a clearer reveal or transformation?
- Which one could only be for this product, and not for a competitor?

---

## How the modes map to your briefs (starting points, not fixed)

| Brief | Comedy | Hero problem-solver | Object only |
|---|---|---|---|
| **EP-133 (teenage engineering)** | Deadpan: making a full track from absurd everyday sounds | A bedroom producer whose laptop setup kills the idea before it starts | Sensory rhythm: pads, knobs and sounds cut to the beat it makes |
| **Nike** | Escalation: excuses not to run, each beaten more absurdly | A specific person mid-comeback (first run after a setback) | Product as the world: tiny runners on a giant shoe landscape |
| **Minor Figures** | Incongruity: barista-level ceremony for a home coffee | Someone whose morning ritual keeps going wrong | Transformation: oat milk pour and texture, macro, in the brand's illustrated world |
| **Granola** | Loophole: 'I take great meeting notes' (they don't) | A founder in back-to-back calls who misses the one thing a client said | UI choreography: messy notes transform into clean, enhanced notes |

Check each brief file for the real product facts before using these. Facts in the brief beat the ideas above.