# Running the experiments from a friend's PC in college

**Archived setup for the 23 December plan.** Use the [current Windows and HPC handoff](../HPC_HANDOFF.md) for the H100 study, including GitHub device login and SSH-only setup.

Updated 23 December 2026. The PC only gives you a place inside the college network. **You** sign in and start the work,
from your Mac or phone. The computing happens on the HPC.

**Why your friend cannot do it for you:** the [NITJ manual](NITJ_HPC_User_Manual_v2.pdf) says each user must work under
their own login, and that sharing passwords or SSH keys ends your access permanently. So your friend prepares the PC, and
you type every password yourself through screen sharing.

**Ask first.** Send this to hpc@nitj.ac.in. If there is an official VPN, you don't need the PC at all: your Mac is enough.

> I have an active H100 booking (user it_25201809) and I am off campus. Is there an official VPN or SSH gateway I can
> use from home? If not, may I operate a PC on campus remotely, signing in myself with my own HPC account?

## What is needed

| What | Who | Notes |
|---|---|---|
| Claude account | you | you sign in; your friend does not need the password |
| GitHub token, this repository only | you | made on the day, see below |
| HPC password | you | typed once to register a new key for that PC. If you don't know it, email hpc@nitj.ac.in before the day |
| Active H100 booking, at least a week left | you | ERP → Equipment Booking |
| PC on the college network, plugged in, never sleeping | friend | the Claude session stops if it sleeps; jobs already on the HPC continue |
| Separate user account on that PC | friend | keeps your logins apart from theirs |
| Git and the Claude desktop app | friend | from git-scm.com and claude.com/download |
| Screen sharing for about 20 minutes | both | for example Chrome Remote Desktop: remotedesktop.google.com/support |

Not needed: Python, a GPU, datasets, models, or any file from your Mac. Everything else is in the repository or already
on the HPC.

**Never send to anyone:** the Mac's SSH key (`~/.ssh/id_ed25519`), the HPC password, the Claude or GitHub password, or
the token.

## Message for your friend

> Hi! Could you help me with about 20 minutes on your PC? I need a computer on the college network.
> 1. Create a new standard user on the PC (Windows: Settings → Accounts → Other users) and sign in to it.
> 2. In that user, install Git (git-scm.com) with the default options, and the Claude app (claude.com/download). Don't
>    sign in to Claude.
> 3. Connect to the college network, plug in the charger, and set sleep to "Never".
> 4. Open remotedesktop.google.com/support in Chrome, choose "Share this screen" and send me the code. I will type my
>    own passwords.
> 5. Afterwards leave the PC on and the lid open. To use it yourself, choose "Switch user", not "Sign out".
> You don't need any password from me. I will remove everything when I am done.

## Your part, through screen sharing

1. **Make the token** on your own Mac, not on the PC. [This link](https://github.com/settings/personal-access-tokens/new?name=campus-pc&description=Temporary+access+from+a+campus+PC&target_name=lovepreet-dev-dev&expires_in=14&contents=write)
   fills in the form: 14 days, Contents read and write. Under **Repository access** choose **Only select repositories** →
   `research_lightllm`, then **Generate token**. Copy it; GitHub shows it once.
2. **Copy the project.** On the PC open Git Bash (on a Mac: Terminal). When a sign-in window appears, choose **Token** and
   paste it. If it asks in the terminal, the user name is `lovepreet-dev-dev` and the token is the password.

   ```bash
   git clone https://github.com/lovepreet-dev-dev/research_lightllm.git && cd research_lightllm
   ```
3. **Connect to the HPC.** This makes a new key for this PC and asks for your HPC password once. Choose a passphrase that
   your friend does not see. Look for the line "Claude can reach the HPC without a prompt".

   ```bash
   bash scripts/remote/setup_laptop.sh
   ```
4. **Open Claude.** Sign in, open the `research_lightllm` folder in the Code tab and turn on **Remote Control**.
5. **Check from your phone or Mac** that you can see this session. Then end the screen sharing.
6. **Start.** Send the text from [START_PROMPT.md](claude_context/START_PROMPT.md) yourself. Claude will ask you once
   before it downloads the models.

While that session works, don't commit from the Mac. Get results with `git pull --ff-only`. After a restart of the PC,
run step 3 again to unlock the key.

## When everything is finished

1. On the PC: `bash scripts/remote/cleanup_laptop.sh` removes its key from the HPC, the saved token and the Claude files.
2. Sign out of the Claude app.
3. Delete the token at github.com → Settings → Developer settings → Fine-grained tokens.
4. Ask your friend to delete the extra user account.
