# Progress Log

## 2026-10-12 — Session 1
**Goal:** Set up project folder and environment
**What I did:**
-
**What broke (exact error message):**
-
**How I fixed it:**
-
**Result / next step:**

## 2026-10-12, Session 1: project setup and Docker

**Goal:** Create the project structure and get the FEniCSx/pulse Dev Container running.

**What I did:**
- Checked the lab PC: i9-12900K (16 cores / 24 threads), 128 GB RAM, 24 GB GPU.
- Created the folder structure (.devcontainer, docs, notebooks, src, data) and starter files.
- Started Docker Desktop and pulled the image ghcr.io/finsberg/fenicsx-pulse. The pull took about 40 minutes (roughly 17:21 to 18:02), with layers showing "Waiting" for a long time. That is a normal queued status.

**Difficulties:**

1. **`mkdir` access denied.**
   - Error: `Access to the path 'cardiac-fem-project' is denied`.
   - Cause: the terminal was in `C:\WINDOWS\system32`, a protected folder.
   - Fix: `cd C:\Users\CITY3` first, then create the project folder.

2. **"Reopen in Container" missing, then "Failed to read dev container configuration".**
   - Cause: [likely the empty devcontainer.json created by New-Item / the extension not installed. Write which one it was.]
   - Fix: [what you changed. Filling in the JSON and saving it fixed the config error.]

3. **Docker engine not responding.**
   - Symptom: `docker version` showed the Client but `"Server":null`, with "Internal Server Error" on the dockerDesktopLinuxEngine pipe.
   - Ruled out: WSL itself. `wsl -l -v` showed Ubuntu and docker-desktop both Running on version 2, and `wsl -d Ubuntu -- echo "wsl works"` passed.
   - Fix: `wsl --terminate docker-desktop`, then a full Docker Desktop restart. `docker version` then showed Server: Docker Desktop 4.38.0 (Engine 27.5.1), and `docker run --rm hello-world` succeeded.
   - Likely cause: the engine VM was hung (inferred, not confirmed).

**Result:** Docker works end to end. Image pulled. VS Code Server install still failing (see next session).

---

## 2026-10-14, Session 2: VS Code Server, network and container start

**Goal:** Get the Dev Container to open and verify the environment.

**Difficulties:**

4. **"Retrying to download VS Code Server".**
   - On 12 Oct the log showed a retry after about 20 seconds. The server file is about 205 MB, so the default timeout was a likely cause.
   - On 14 Oct VS Code had auto-updated (commit 2a59476c... instead of 04c0d99f...), so a file cached by hand for the old commit was no longer used. The cache folder is keyed by commit hash.
   - `curl` then failed with `curl: (7) Failed to connect to vscode.download.prss.microsoft.com port 443`, even after a device restart.

5. **Diagnosis of the connection failure.**
   - `Test-NetConnection vscode.download.prss.microsoft.com -Port 443` returned `TcpTestSucceeded: False` for 182.176.156.16/17, while ping to them worked (26 ms).
   - Campus DNS (10.130.0.1, 10.99.0.17, 10.99.0.9) was giving those addresses. They look like a cache node that answers ping but not HTTPS (inferred from the address range).
   - Attempt to change DNS: `Set-DnsClientServerAddress` failed with `PermissionDenied` (CIM exception). Network settings are locked on this managed PC. Nothing was changed.
   - `nslookup vscode.download.prss.microsoft.com 8.8.8.8` returned Akamai addresses 119.63.140.120 and 119.63.140.115. `Test-NetConnection 119.63.140.120 -Port 443` returned True.

6. **Workaround and verification.**
   - Downloaded with `curl.exe -4 -L --http1.1 --resolve vscode.download.prss.microsoft.com:443:119.63.140.120 ...` into the VS Code cache folder for commit 2a59476c....
   - File size: 232,637,847 bytes.
   - SHA-256 5711ed2690e550d52ca8531bcd349e273ed7b4e0b22180767a9338fd572de2ba matched the published X-SHA256 header.
   - VS Code then found the cached file, showed "Installing server", and the container opened.

7. **Extension install timeouts.**
   - Log showed `AggregateError [ETIMEDOUT]` on ms-toolsai.gallery.vsassets.io while installing the Jupyter extensions. Three smaller Jupyter extensions installed; the main Jupyter and slideshow ones retried.
   - Likely the same campus network problem (inferred).
   - Outcome: [Jupyter installed after retry / removed from devcontainer.json / to retry later].

8. **Git typos.** `git log --online` (should be `--oneline`) and `git commit git commit -m` (command repeated). No harm done; fixed by retyping.

**Results (verified inside the container):**
- dolfinx 0.11.0.post0, fenicsx-pulse 0.11.1, nproc 24, 62 GiB RAM.
- Note: `import fenicsx_pulse` prints a DeprecationWarning. Use `import pulse` in my code.
- Git: local commits only; `git remote -v` is empty, so nothing is pushed to GitHub. Branch is `master`.

**Lessons for my write-up:**
- Several failures were network-level and intermittent, not faults in the project setup.
- Error messages often named the symptom, not the cause (for example "failed to read configuration").
- Ruling out causes (working directory, WSL) was as useful as finding the fix.

**Next:** Poisson smoke test, then run the unmodified fenicsx-pulse demo and time it. Then the Lamé validation.

**Result:** Smoke test: Poisson solve OK, max u = 0.07344576657891957 (16x16 mesh, dolfinx 0.11.0.post0)
-