# Hostile prose review

Reviewer stance: hostile to AI-sounding prose. Suggestions only. Nothing below has been applied to the manuscript.

The draft is mostly plain and specific. It does not lean on words like delve, crucial, landscape, or novel as a boast. The places that read as generated are repetition, signposting, and stacked qualifications. The suggestions keep the claims at their present strength.

## 1. Abstract, the catalogue before the result

The abstract spends its middle on a list of derived objects, each with its caveats, before it says what was measured.

Current:

> From this description we derive a torque–speed actuator envelope; a hierarchy of bounds on joint work, each with its assumptions, in which the conditional bound is never larger than the peak-power bound for monotone, speed-limited motion; an energy ceiling on takeoff speed, with the rigorous per-trajectory bound, the conditional pose-pair bound, the sampled frontier estimate and the global ceiling kept distinct; a static-equilibrium certificate relative to a stated contact model; and the joint loads induced by a contact.

Suggested:

> From this description we derive an actuator envelope, bounds on joint work and takeoff energy, a static-equilibrium certificate, and the joint loads induced by a contact. Each is stated with the assumptions it needs.

The four energy statuses are the subject of Section 3.6. They do not need to be named in the abstract.

## 2. Abstract, the closing label

Current:

> The implementation, Generalized Robotic Intelligence Software (GRIS), is a proof of concept.

"Proof of concept" is a stock closer and it pulls attention off the measurements. Suggested: end on the simulation sentence, and name GRIS once earlier, where the method is introduced.

## 3. Introduction 1.5, Organisation

The paragraph that lists what each later section does is a table of contents in prose. The contents pages already do that. Suggested: delete Section 1.5.

## 4. The same three results, four times

The recruitment result, the throw-work result, and the starting-motion result are stated in the abstract, in the contribution list (1.3), in the discussion (7.1), and again in the conclusion. A hostile reader reads the fourth statement as padding.

Suggested: keep the abstract and Section 5. In 7.1 and the conclusion, say what the three results imply about the question, and do not restate the numbers and the conditions in full.

## 5. Contribution list written as an inventory

Item 1 of Section 1.3 lists the derived quantities the way the abstract does, including "kept logically separate". Suggested:

> 1. A body specification with provenance, and the quantities derived from it before any search (Section 3).

## 6. "In this work"

Four uses. Two are harmless. The one in Section 5.6 is a gloss on a sentence that already said the point:

> This is the sense in which the body is an experimental variable in this work: for this body and task the organisation of the movement depends on the capacities, and the dependence can be sampled.

Suggested:

> The body is an experimental variable here: for this body and this task, changing the capacities in the specification changes how the movement is organised.

## 7. Novelty subsection

Section 2.10 is careful, which is good, but it is written as a defence:

> To our knowledge the following combination has not been reported, and we state it with the caveat that our literature search was not systematic: ... If any element of that combination has clear precedent we have missed, the claim should be narrowed accordingly.

Suggested: state the combination once, and put the caveat in one short sentence. Drop the last sentence, which invites the reviewer to do the narrowing.

## 8. Limitations that restate the same boundary

Section 7.2 is organised well by topic. The conclusion then repeats the boundary:

> These are simulation results on a small number of bodies and tasks, obtained with a simple optimizer, and their magnitudes are less secure than their directions.

Suggested: keep that sentence in the conclusion, and cut any sentence in 7.2 that says the same thing in the same words. Do not remove the specific limitations (contact time constant, envelope version, seed counts).

## 9. Internal voice

Phrases such as "the project's internal record", "grade A", and file paths belong in Appendix C. They are mostly already there. Where a grade appears in the main text next to a result, a hostile reader takes it as an audit note. Suggested: leave one sentence saying that grades are defined in Appendix C, and do not attach a grade to each clause in Section 5.8's numbered summary.

## 10. What not to change

The tennis-serve paragraph is concrete and should stay. The page-4 questions Q1–Q3 are specific. The separation of energy ceilings in Section 3 is a scientific distinction, not filler; only the abstract's repetition of it should go. Do not smooth the true negatives in Section 6 and Appendix A into vaguer language.
