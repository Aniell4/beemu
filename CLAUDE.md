# Working on beemu

## Editing files

**Use `Read`, `Write`, and `Edit`. Never edit a file through the shell.**

That means no `python - <<'PY'`, no `sed -i`, no `cat > file`, no `>>`
appends, no heredocs, and no `perl -pi`. Not for a one-line change, not for a
"quick" constant, not for applying several small edits at once, not because
the edit is mechanical, and not because batching them into one Bash call
looks cheaper. There is no size or urgency threshold that makes it acceptable.

Why: shell edits are invisible to the harness's file tracking, they silently
succeed when the match was wrong, they produce no reviewable diff, and a
half-applied `python` patch leaves the tree in a state nobody asked for. The
direct tools fail loudly instead, which is the entire point.

If a change touches many places, use `Edit` with `replace_all`, or make
several `Edit` calls. Several tool calls is the correct cost.

The shell is still right for: building, running tests, `git`, running the
emulator, `grep`/`rg`, and inspecting the host. Reading a file to decide
something is `Read`, not `sed -n`.

## Verifying

- The gate is `cargo test --release` and `cargo clippy --release
  --all-targets`. Both must be clean before committing — the project has been
  at zero clippy warnings, keep it there.
- Device work is not done when the tests pass. It is done when the guest
  agrees: boot it and check what the guest reports (`dmesg`, `/proc`, `/sys`),
  or screenshot the window. A model that satisfies its own unit tests and not
  the driver is the normal failure mode here, not the exotic one.
- Never commit before testing against a running VM.

## The machine

- **No concessions to being a virtual machine.** Devices are real ones a stock
  driver binds to: an Intel 82574L NIC, a VESA display, xHCI with USB HID.
  Paravirtual devices are excluded on purpose — Windows has no in-box driver
  for them, and they announce what the machine is.
- **It must boot Windows eventually.** Nothing may be hardcoded for Linux.
  When a choice is available, take the one both systems drive.
- **The data path must not leave the guest.** Framebuffers, descriptor rings
  and transfer rings live in guest memory; only doorbells trap. A device model
  that traps per byte is wrong even when it works.
- A doorbell write cannot do its own work — answering a register access gives
  the device no bus. Record it and let the machine service it with a bus in
  hand. See `e1000::doorbell_rang` and `Xhci::wants_service`.

## Comments

Explain *why*, and what breaks otherwise. Prefer the concrete failure a
decision prevents over a restatement of the code. Where a bug cost real
debugging time, the comment should say what it looked like from the outside —
those are the notes that pay for themselves.
