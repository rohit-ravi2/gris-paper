# Reference candidates (round 2) — bibliographic verification

Date checked: 2026-12-02. Every field below is copied from the cited record; nothing is filled in from memory.
Fields not present in an authoritative record are marked NOT VERIFIED and left out of the BibTeX.

Status summary:

| Key | Bibliographic fields | Abstract read from |
|---|---|---|
| `mordatch2012cio_tog` | Verified (Crossref). ACM article number NOT VERIFIED | Crossref abstract field |
| `throw2011mmt` | Verified (Crossref, single candidate) | NOT read directly: publisher page blocked; search-engine snippets only |
| `ruscelli2022horizon` | Verified (Crossref) | Crossref abstract field |
| `lembono2020memory` | Verified (Crossref + arXiv) | arXiv abstract |

---

## 1. mordatch2012cio_tog

DOI check: `10.1145/2185520.2185539` IS this paper (Crossref title, authors and journal all match).

```bibtex
@article{mordatch2012cio_tog,
  author  = {Mordatch, Igor and Todorov, Emanuel and Popovi{\'c}, Zoran},
  title   = {Discovery of complex behaviors through contact-invariant optimization},
  journal = {ACM Transactions on Graphics},
  volume  = {31},
  number  = {4},
  pages   = {1--8},
  year    = {2012},
  month   = jul,
  doi     = {10.1145/2185520.2185539}
}
```

URLs checked:
- https://api.crossref.org/works/10.1145/2185520.2185539 (primary)
- https://doi.org/10.1145/2185520.2185539 with `Accept: application/x-bibtex` (same data)
- https://api.openalex.org/works/doi:10.1145/2185520.2185539 (cross-check; agrees)
- https://dl.acm.org/doi/10.1145/2185520.2185539 — HTTP 403, not read

Raw fields seen (Crossref):
- author: Igor Mordatch (first); Emanuel Todorov; Zoran Popović
- title: "Discovery of complex behaviors through contact-invariant optimization" (sentence case as recorded)
- container-title: ACM Transactions on Graphics
- volume: 31; issue: 4; page: 1-8; article-number: absent
- published / issued / published-online: 2012-07; published-print: 2012-08-05
- type: journal-article; publisher: Association for Computing Machinery (ACM); ISSN 1557-7368
- OpenAlex lists the second author as "Emanuel V. Todorov"; Crossref has "Emanuel Todorov".

NOT VERIFIED:
- ACM article number. Crossref records only pages 1-8 and no article number. The ACM page returned 403 and DBLP
  served a bot challenge, so the "Article 43" style number could not be confirmed. Do not add it without checking
  the ACM page by hand.
- The "(SIGGRAPH)" / "Proc. SIGGRAPH 2012" label is not in the Crossref record.

Summary (from the Crossref abstract): A motion synthesis framework that produces behaviors such as getting up,
crawling, climbing, moving heavy objects, hand-stands and two-character cooperative actions, for characters of
arbitrary morphology, fully automatically and without motion capture or pre-existing examples. Its core,
contact-invariant optimization (CIO), augments the search space with scalar variables indicating whether each
potential contact is active in each movement phase; these enter both the cost and the dynamics (enabling/disabling
contact forces) and are optimized jointly with the movement trajectory. The abstract states it uses a feature-based
model of physics and a continuation scheme with helper forces at potential contacts, and leaves a full physics model
to future work.

---

## 2. throw2011mmt

```bibtex
@article{throw2011mmt,
  author  = {Kim, Joo H.},
  title   = {Optimization of throwing motion planning for whole-body humanoid mechanism: Sidearm and maximum distance},
  journal = {Mechanism and Machine Theory},
  volume  = {46},
  number  = {4},
  pages   = {438--453},
  year    = {2011},
  month   = apr,
  doi     = {10.1016/j.mechmachtheory.2010.11.019}
}
```

URLs checked:
- https://api.crossref.org/works?query.bibliographic=optimization+throwing+motion+planning+whole-body+humanoid+mechanism&filter=container-title:Mechanism+and+Machine+Theory&rows=8 (search)
- https://api.crossref.org/works/10.1016/j.mechmachtheory.2010.11.019 (primary record)
- https://doi.org/10.1016/j.mechmachtheory.2010.11.019 with `Accept: application/x-bibtex` (same data); the DOI resolves to ScienceDirect PII S0094114X10002168
- https://api.openalex.org/works/doi:10.1016/j.mechmachtheory.2010.11.019 (cross-check; agrees, no abstract)
- https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.mechmachtheory.2010.11.019 (agrees; abstract elided by publisher)
- https://www.sciencedirect.com/science/article/abs/pii/S0094114X10002168 — HTTP 403 / script-only shell, abstract not readable

Raw fields seen (Crossref):
- author: Joo H. Kim (first, sole author)
- title: "Optimization of throwing motion planning for whole-body humanoid mechanism: Sidearm and maximum distance"
- container-title: Mechanism and Machine Theory
- volume: 46; issue: 4; page: 438-453
- published-print / issued: 2011-04
- type: journal-article; publisher: Elsevier BV; ISSN 0094-114X
- abstract: not deposited in Crossref

Candidates: the search returned exactly one matching record (score 57.4). The next hits (score <= 24) are unrelated
(Cibert & Hugel 2013 humanoid backbone; Gao et al. 2023 jumping robot; etc.). No competing candidate.
Note the DOI suffix is 2010.11.019 (accepted 2010) but the issue is April 2011.

Summary — LOWER CONFIDENCE, abstract not read at the source. The publisher page was blocked and no open API carries
the abstract. The following comes only from search-engine snippets of the ScienceDirect / ResearchGate abstract and
should be checked against the paper before being relied on: the paper builds on the author's earlier throwing work
and presents optimization formulations for whole-body humanoid sidearm throws and maximum-distance throws, keeping
the mechanism dynamically balanced (keywords include Zero-Moment Point and dynamic model); the optimization yields
the motion, actuator torques, release parameters and object trajectory, and larger arm/torso ranges of motion are
reported to give longer throws through higher release height and speed.

---

## 3. ruscelli2022horizon

First author is Ruscelli, so the key stays `ruscelli2022horizon`.

```bibtex
@article{ruscelli2022horizon,
  author  = {Ruscelli, Francesco and Laurenzi, Arturo and Tsagarakis, Nikos G. and Mingo Hoffman, Enrico},
  title   = {Horizon: A Trajectory Optimization Framework for Robotic Systems},
  journal = {Frontiers in Robotics and AI},
  volume  = {9},
  pages   = {899025},
  year    = {2022},
  doi     = {10.3389/frobt.2022.899025}
}
```

URL checked:
- https://api.crossref.org/works/10.3389/frobt.2022.899025

Raw fields seen (Crossref):
- author: Francesco Ruscelli (first); Arturo Laurenzi; Nikos G. Tsagarakis; Enrico Mingo Hoffman
  (family name recorded as "Mingo Hoffman", given "Enrico")
- title: "Horizon: A Trajectory Optimization Framework for Robotic Systems"
- container-title: Frontiers in Robotics and AI
- volume: 9; issue: absent; page: absent; article-number: 899025
- published / published-online / issued: 2022-07-13
- type: journal-article; publisher: Frontiers Media SA

Summary (from the Crossref abstract): Horizon is an open-source trajectory optimization framework for robots with a
Python API. It uses direct simultaneous methods to transcribe the optimal control problem into a nonlinear program,
with support for fixed- and floating-base systems, contact switching, variable time nodes, and multiple
transcriptions, integrators and solvers (off-the-shelf solvers plus two custom ones, GN-SQP and iLQR). Solutions can
be stored for warm-starting and re-sampled at a different frequency while enforcing dynamic feasibility; the case
study is a twisting jump on the Spot quadruped.

---

## 4. lembono2020memory

```bibtex
@article{lembono2020memory,
  author  = {Lembono, Teguh Santoso and Paolillo, Antonio and Pignat, Emmanuel and Calinon, Sylvain},
  title   = {Memory of Motion for Warm-Starting Trajectory Optimization},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {5},
  number  = {2},
  pages   = {2594--2601},
  year    = {2020},
  month   = apr,
  doi     = {10.1109/LRA.2020.2972893}
}
```

URLs checked:
- https://api.crossref.org/works?query.bibliographic=Lembono+Memory+of+Motion+for+Warm-Starting+Trajectory+Optimization&rows=5 (top hit, score 54.4)
- https://export.arxiv.org/api/query?search_query=all:%22Memory+of+Motion+for+Warm-Starting+Trajectory+Optimization%22 -> arXiv:1907.01474v4
- https://api.openalex.org/works/doi:10.1109/LRA.2020.2972893 and https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/LRA.2020.2972893 (cross-checks; agree)

Raw fields seen (Crossref):
- author: Teguh Santoso Lembono (first); Antonio Paolillo; Emmanuel Pignat; Sylvain Calinon
- title: "Memory of Motion for Warm-Starting Trajectory Optimization"
- container-title: IEEE Robotics and Automation Letters
- volume: 5; issue: 2; page: 2594-2601
- published-print / issued: 2020-04
- DOI: 10.1109/lra.2020.2972893; type: journal-article; publisher: IEEE

Raw fields seen (arXiv 1907.01474v4):
- title: "Memory of Motion for Warm-starting Trajectory Optimization"; first submitted 2019-07-02
- journal_ref: "IEEE Robotics and Automation Letters, vol. 5, no. 2, pp. 2594-2601, April 2020"
- doi: 10.1109/LRA.2020.2972893

Do not confuse with a separate paper by the same first author that appeared second in the search:
Lembono, Mastalli, Fernbach, Mansard, Calinon, "Learning How to Walk: Warm-starting Optimal Control Solver with
Memory of Motion", ICRA 2020, pp. 1357-1363, doi:10.1109/icra40945.2020.9196727.

Summary (from the arXiv abstract): Builds a "memory of motion" from a database of robot paths to supply initial
guesses for trajectory optimization in motion planning; function approximators with dimensionality reduction learn
the mapping from task to robot path. It compares k-nearest neighbor, Gaussian process regression and Bayesian
Gaussian mixture regression, shows the memory can serve as a metric for choosing among several goals, and reports
that an ensemble of approximators significantly improves warm-starting; demonstrated on the PR2 dual-arm robot and
the Atlas humanoid.
