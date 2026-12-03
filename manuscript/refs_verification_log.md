# Reference verification log (2026-12-02)

Method: Crossref REST API (DOI registry metadata) for every DOI-bearing item; arXiv API for preprints; PubMed E-utilities, HAL API and Open Library where noted. Fields not confirmed by a source were left out of the .bib rather than guessed.

| key | status | source URL used | notes / corrections to draft description |
|---|---|---|---|
| hansen2001cmaes | VERIFIED | https://doi.org/10.1162/106365601750190398 | Pages 159-195. No correction. |
| hansen2016tutorial | VERIFIED | https://arxiv.org/abs/1604.00772 | Sole author Nikolaus Hansen; arXiv submitted 2016-04-04 (v2 is latest listed). primaryClass cs.LG is from memory of the listing, not from the API output I captured; drop it if strictness matters. |
| rubinstein1999ce | VERIFIED | https://doi.org/10.1023/A:1010091220143 | Vol 1(2), pp. 127-190. Crossref lists author as "Reuven Rubinstein" (no middle initial). |
| orin2013centroidal | VERIFIED | https://doi.org/10.1007/s10514-013-9341-4 | Vol 35, issue 2-3, pp. 161-176. |
| koolen2012capturability | VERIFIED | https://doi.org/10.1177/0278364912452673 | Full title has subtitle ": Theory and application to three simple gait models". Pp. 1094-1113. |
| pratt2006capture | VERIFIED | https://doi.org/10.1109/ICHR.2006.321385 | Pp. 200-207. |
| caron2015cwc | VERIFIED | https://doi.org/10.1109/ICRA.2015.7139910 | Pp. 5107-5112. |
| deits2014footstep | VERIFIED | https://doi.org/10.1109/HUMANOIDS.2014.7041373 | Pp. 279-286. (A DTIC report copy with DOI 10.21236/ada609276 also exists; the Humanoids paper is the one cited.) |
| vukobratovic2004zmp | VERIFIED | https://doi.org/10.1142/S0219843604000083 | Vol 1(1), pp. 157-173. |
| kajita2003preview | VERIFIED | https://doi.org/10.1109/ROBOT.2003.1241826 | Full author list: Kajita, Kanehiro, Kaneko, Fujiwara, Harada, Yokoi, Hirukawa (initials only in Crossref). Pp. 1620-1626. Proceedings volume number not confirmed, omitted. |
| dai2014centroidal | VERIFIED | https://doi.org/10.1109/HUMANOIDS.2014.7041375 | Pp. 295-302. |
| posa2014contact | VERIFIED | https://doi.org/10.1177/0278364913506757 | Pp. 69-81. |
| mordatch2012cio | VERIFIED | https://doi.org/10.1145/2185520.2185539 | ACM TOG 31(4), 2012; Crossref gives pages 1-8. ACM article number not returned by Crossref and DBLP was unreachable (bot wall), so it is not in the .bib. |
| tassa2012synthesis | VERIFIED | https://doi.org/10.1109/IROS.2012.6386025 | Pp. 4906-4913. |
| peng2018deepmimic | VERIFIED | https://doi.org/10.1145/3197517.3201311 | Title/subtitle confirmed; Crossref pages 1-14. ACM article number not confirmed, omitted. |
| harvey2020lafan | VERIFIED | https://doi.org/10.1145/3386569.3392480 | First author is "Félix G. Harvey". Crossref gives no pages/article number; omitted. The claim that this paper introduces LAFAN1 was not checked against the paper text (metadata-only verification). |
| putnam1993sequential | VERIFIED | https://doi.org/10.1016/0021-9290(93)90084-R ; https://pubmed.ncbi.nlm.nih.gov/8505347/ | Vol 26 Suppl 1, pp. 125-135 (PubMed confirms the supplement). |
| yoshikawa1985manipulability | VERIFIED | https://doi.org/10.1177/027836498500400201 | Pp. 3-9. |
| khatib1995inertial | VERIFIED | https://doi.org/10.1177/027836499501400103 | Pp. 19-36. |
| walker1994impact | VERIFIED | https://doi.org/10.1109/70.326571 | Pp. 670-683. |
| wieber2006viability | VERIFIED (with correction) | https://doi.org/10.1109/IROS.2008.4651022 ; https://inria.hal.science/inria-00390555v1 | No work titled "Viability and predictive control for legged robots" (2006) was found. The existing paper is P.-B. Wieber, "Viability and predictive control for safe locomotion", IEEE/RSJ IROS 2008, pp. 1103-1108. Entry uses the requested key but year is 2008; consider renaming the key. The alternative also exists: P.-B. Wieber, "On the stability of walking systems", Proc. International Workshop on Humanoid and Human Friendly Robotics, Tsukuba, Japan, 2002 (HAL inria-00390866, https://inria.hal.science/inria-00390866v1; no DOI) - not added to the .bib since only one key was given. |
| aubin1991viability | VERIFIED | https://openlibrary.org/search.json?title=Viability+Theory&author=Aubin ; https://doi.org/10.1007/978-0-8176-4910-4 | Open Library record: Birkhäuser, 1991, ISBN 0-8176-3571-8. The DOI belongs to the 2009 Modern Birkhäuser Classics reprint, so it is not in the 1991 entry. Series name not confirmed, omitted. |
| alexander1995jump | VERIFIED | https://doi.org/10.1098/rstb.1995.0024 | Vol 347, issue 1321, pp. 235-248. |
| pandy1990jump | VERIFIED | https://doi.org/10.1016/0021-9290(90)90376-E | Pp. 1185-1198. |
| anderson2007torque | VERIFIED | https://doi.org/10.1016/j.jbiomech.2007.03.022 | Pp. 3105-3113. No correction. |
| bobbert1996cmj | VERIFIED | https://doi.org/10.1097/00005768-199611000-00009 | No correction. |
| bobbert1994strength | VERIFIED | https://doi.org/10.1249/00005768-199408000-00013 ; https://pubmed.ncbi.nlm.nih.gov/7968418/ | Subtitle "a simulation study" confirmed by PubMed (absent in Crossref). |
| kyne2025jump | VERIFIED | https://doi.org/10.3390/sports13110379 | Hamish Kyne, John B. Cronin; Sports 13(11):379, published 2025-11-03. No correction. |
| winter2009biomechanics | VERIFIED | https://doi.org/10.1002/9780470549148 | Wiley monograph record dated 2009-09-23 (the 4th edition; the edition number itself is not a Crossref field). |
| deleva1996inertia | VERIFIED | https://doi.org/10.1016/0021-9290(95)00178-6 | Author "Paolo de Leva". No correction. |
| radosavovic2024humanoid | VERIFIED | https://doi.org/10.1126/scirobotics.adi9579 | Authors: Radosavovic, Xiao, Zhang, Darrell, Malik, Sreenath. Vol 9, issue 89, article eadi9579, 2024-04-17. |
| he2025asap | VERIFIED | https://arxiv.org/abs/2502.01143 ; https://doi.org/10.15607/RSS.2025.XXI.066 | arXiv:2502.01143 (2025-02-03), published at Robotics: Science and Systems XXI (2025). 18 authors. arXiv metadata spells the 9th author "Sobanbab"; Crossref/RSS gives "Sobanbabu", used here. arXiv lists "Linxi 'Jim' Fan". |
| wensing2023survey | VERIFIED | https://doi.org/10.1109/TRO.2023.3324580 | IEEE T-RO vol 40, pp. 43-63, year 2024 (DOI minted 2023). Key says 2023; publication year is 2024. |
| kim2019wbic | VERIFIED | https://arxiv.org/abs/1909.06586 | Authors: Donghyun Kim, Jared Di Carlo, Benjamin Katz, Gerardo Bledt, Sangbae Kim. arXiv only (2019-09-14); no journal/conference version found in Crossref. This is the Mini Cheetah WBIC+MPC paper; the Cheetah 3 convex-MPC paper is a different work (Di Carlo et al., IROS 2018, 10.1109/IROS.2018.8594448), not added. |
| faity2021reserve | VERIFIED | https://doi.org/10.1038/s41598-021-02338-4 | Exact paper: Faity, Mottet, Pla, Froger, "The reserve of joint torque determines movement coordination", Scientific Reports 11:23008, 2021-11-26. Draft author list missed Simon Pla; year is 2021 so key is faity2021reserve. bioRxiv preprint: 10.1101/2021.04.12.439505. Topic match to "arm/trunk recruitment in reaching" inferred from title only; abstract not read. |
| sleiman2021unified | VERIFIED | https://doi.org/10.1109/LRA.2021.3068908 | RA-L 6(3), pp. 4688-4695, July 2021. |

UNVERIFIED: none.


## Revision r2 additions (checked 2026-12-02)

Checked by a sub-agent against the Crossref REST API (generic client, no project details sent); raw fields and URLs are in `refs_r2_candidates.md`.

| key | check | result |
|---|---|---|
| `mordatch2012cio` (already in refs.bib) | api.crossref.org/works/10.1145/2185520.2185539; doi.org BibTeX; OpenAlex | VERIFIED: Mordatch, Todorov, Popovic; ACM Trans. Graph. 31(4), 1-8, 2012. Existing entry matches; no change. ACM article number and the "SIGGRAPH" label are not in the Crossref record and are not printed. |
| `kim2011throwing` | Crossref bibliographic search restricted to Mechanism and Machine Theory, then api.crossref.org/works/10.1016/j.mechmachtheory.2010.11.019; OpenAlex; Semantic Scholar | VERIFIED (bibliographic fields): Joo H. Kim, sole author; "Optimization of throwing motion planning for whole-body humanoid mechanism: Sidearm and maximum distance"; MMT 46(4), 438-453, April 2011. Only one candidate. Abstract could NOT be read at the publisher (403); the paper is described in the text only at the level of its title. |
| `ruscelli2022horizon` | api.crossref.org/works/10.3389/frobt.2022.899025 | VERIFIED: Ruscelli, Laurenzi, Tsagarakis, Mingo Hoffman; Front. Robot. AI 9, article 899025, 2022. |
| `lembono2020memory` | Crossref bibliographic search; arXiv:1907.01474v4 journal_ref | VERIFIED: Lembono, Paolillo, Pignat, Calinon; IEEE RA-L 5(2), 2594-2601, 2020, doi 10.1109/LRA.2020.2972893. (Not the ICRA 2020 "Learning How to Walk" paper.) |

No candidate was omitted as unverifiable. No other reference was added in r2.

## Addendum, 3 December 2026 (rev1)

- harvey2020lafan: claim-support check done. The ACM TOG abstract of "Robust Motion In-betweening" (doi 10.1145/3386569.3392480) states that the work presents and releases LaFAN1, "a novel high quality motion capture dataset"; the Ubisoft La Forge dataset repository README (github.com/ubisoft/ubisoft-laforge-animation-dataset) names the dataset "LAFAN1" and asks users to cite this paper. The citation supports the sentence that the clips come from the LAFAN1 data.
