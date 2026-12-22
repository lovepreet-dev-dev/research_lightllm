# Global instructions (all projects)

## Always keep an agent context file

In every project, keep a context file so any other agent (or a later session) can pick up the work:

- `AGENTS.md` at the repo root (read by most coding agents), plus `CLAUDE.md` containing `@AGENTS.md`
  so Claude Code loads it automatically. If the project already has one of them, update it instead.
- Contents: what the project is and for whom; how to build, run and test it on this machine
  (including gotchas); layout of the code; key decisions and why; what is verified and how; current
  status, open items and next steps; working rules (branches, commits).
- Create it when starting work on a project that lacks one, and update it at the end of every
  working session (commit it with the work). Keep it current rather than long.
- Every project's AGENTS.md must also have these five lines, filled in for that project:
  1. How to run the app and the tests (exact commands).
  2. Folders an agent must never touch.
  3. "Ask before adding a new package or dependency."
  4. Naming and code style, in two lines.
  5. "Run the tests before you say it's done."

## How to work (all agents)

- For code changes that take more than a few steps, state the goal and how you will check it
  before you start (a few lines in the conversation, not a separate file). Skip this for small fixes.
- Check your work with what the project already has (tests, type check, linter, build) and fix
  until it passes. Report the command you ran and its result. If nothing covers the change, say so
  instead of claiming it works; don't add new test tooling without asking.
- If you hit the same error twice, stop retrying the same fix. Look into a few other possible
  causes or fixes, pick one and say why, then implement it.
