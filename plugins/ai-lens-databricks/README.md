# ai-lens-databricks (Claude Code plugin)

One skill, `/ai-lens-databricks`. Run it inside the project of any Python AI system. Claude reads
the code, asks what the app is for, and shows you the checks it plans for this system: judges
written for its own steps, free code checks, and the ready-made judges that fit. After your OK it
adds the tracing lines, writes `ailens.yaml` and the judge files, tests them, and tells you the
two lines to put in `.env`. Then you start your app.

Every system gets its own checks: the judges are written from that system's code, not copied.
Run the skill again when the app changes, and it updates the checks.

It asks before it changes code and before anything that costs money (AI judge calls). It never
opens `.env` or other secret files.

Needs: the AI Lens for Databricks folder on the same computer (this repository), Python 3.10+,
and a Databricks login (a CLI profile, or a team login in the app's `.env`).

Files:
- `skills/ai-lens-databricks/SKILL.md` - the steps Claude follows
- `skills/ai-lens-databricks/references/choosing-checks.md` - the menu of check types
- `skills/ai-lens-databricks/references/writing-judges.md` - how to write a judge for this system
- `skills/ai-lens-databricks/assets/ailens.yaml` - settings file template
- `skills/ai-lens-databricks/assets/rubric-prompt-template.md` - template for a judge rubric
