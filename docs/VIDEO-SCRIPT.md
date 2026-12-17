# Video script, problem 1.4 (about 2 minutes, 300 words)

Pages to record from: `/pitch/` (six full-screen slides) or `/present/` (one scrolling page with the words).
Organisers ask for a '~2-minute video about the project' (agenda page, read 17 Dec 2026). You record and upload; nothing here is sent anywhere.

## Slide 1 (0:00 to 0:15): What are these molecules, and how sure are you?

On screen: 13 unknown molecules from a meteorite, imaged by atomic force microscopy with a carbon monoxide tip.

Say: "These are single molecules from a meteorite, photographed with a microscope whose tip ends in one carbon monoxide molecule. Problem 1.4 asks two things: what are they, and how sure are you?"

## Slide 2 (0:15 to 0:35): Guess and check, 192 times

On screen: A library of 192 candidates, each simulated with the probe-particle model, ranked by how well the pictures match.

Say: "Our team guesses and checks. We built a library of 192 candidate molecules, simulated what each one would look like with the probe-particle model, and rank the candidates by how well the simulated picture matches the measured one, across a stack of tip heights."

## Slide 3 (0:35 to 0:55): Right 86 % of the time, and not by memorising

On screen: n = 384 simulated stacks, interval 82 to 90. Six splits: the hardest costs 2.3 points.

Say: "On 384 simulated image stacks the top pick is right 86 percent of the time. We then split the molecules six ways, holding out whole ring systems, whole elements, even whole clusters of look-alike images. The score drops by two points at most. This method is not memorising."

## Slide 4 (0:55 to 1:20): Confidence you can check, with one condition

On screen: Stated 90 %+ is right 98 %. But with the true molecule removed it barely notices (AUROC 0.66), and only 10 of 19 families are reported in meteorites.

Say: "The confidence is calibrated. When it says ninety percent or more, it is right ninety-eight percent of the time, and if it answers only the surest half, the error is two percent. But remove the true molecule from the library and it barely notices. So the confidence depends on whether the answer is on the list. A literature search through Valency shows only ten of our nineteen molecule families were ever reported with meteorites."

## Slide 5 (1:20 to 1:42): On real images: right once in three, and we found why

On screen: Three measured sets of known molecules. The failing one has a model bent by 1.5 angstrom.

Say: "Then the real test. On three measured image sets of known molecules, it is right once. We looked at why. The library's model of the failing molecule is bent by one and a half angstroms, where the real molecule lies flat. So the simulation shows two lobes, and the microscope shows four."

## Slide 6 (1:42 to 2:00): What we claim, and what we do not

On screen: A reproducible workflow, ranked candidates, measured confidence. No identity for any unknown yet.

Say: "So here is what we claim: a reproducible workflow, ranked candidates for every field, and confidence we actually measured. What we do not claim is an identity for any unknown, yet. The next test takes an hour: flatten that one model and rank again. Everything is open in our repository."

## If the team wants only a 30-second evaluation segment

Use slides 3 to 5 trimmed to: "On simulated images the top pick is right 86 percent of the time, and harder splits cost two points at most. Stated ninety percent confidence comes true. But on three measured image sets of known molecules it is right once, and we traced that failure to a bent model of the molecule in the library."
