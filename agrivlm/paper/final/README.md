# Final paper files

| File | Use |
|---|---|
| `paper_anonymous_submission.pdf` | Upload for double-blind review (no authors, institution or acknowledgment). Built from `../submission.tex`. |
| `paper_camera_ready.pdf` | Named version (author block + NIT Jalandhar HPC acknowledgment). Built from `../main.tex`. |

Rebuild: `cd agrivlm/paper && tectonic -X compile submission.tex && tectonic -X compile main.tex`.
Both builds use the same source; `\anonymous` (set in `submission.tex`) switches the author block, the
HPC/institution mentions and the acknowledgment. Every number comes from `generated/`, produced by
`scripts/paper_numbers.py` from `outputs/`.

Authors (named version): Lovepreet Sharma (contact, lovepreets.da.25@nitj.ac.in) and Jaspal Kaur Saini,
Department of Information Technology, NIT Jalandhar. The named version links the code repository
https://github.com/lovepreet-dev-dev/agrivlm (private until acceptance); the anonymous version says the link is
withheld for review. Both versions carry an AI-use statement in the Acknowledgment.

Before submitting: supervisor approval, check the target venue's page limit and template (currently IEEE
conference format, 8 pages including references), similarity check, and the venue's AI-disclosure rule.
