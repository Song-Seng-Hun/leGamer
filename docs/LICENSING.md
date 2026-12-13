# Noncommercial project and third-party components

Project-owned code uses PolyForm Noncommercial 1.0.0 (root LICENSE). Commercial
use outside its permitted purposes needs separate written permission. This
restriction applies to project-owned material, not to third-party components.

## Optional Qt UI

The UI imports only PySide6 QtCore, QtGui and QtWidgets. Use
`PySide6-Essentials>=6.9.3,<6.10` and matching Shiboken6; no PyQt or PySide Addons
fallback is selected. Qt6.9.3 is the verified baseline; older Qt6.8 mutates
Python3.10 typing.Self and can break PyTorch optimizer initialization. Check the license of any newly introduced Qt module
before adding it; some modules are GPL-only.

For local development, create a virtual environment and install `.[ui]`.
On Windows, run the tray with that environment's interpreter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[ui]"
.\.venv\Scripts\python.exe scripts/legamer_tray.py
```

Use a separately installed H-nets package or LEGAMER_HNETS_SOURCE for model
features; the core recorder/UI does not import the policy backend.

PySide6 / Shiboken and eligible Qt modules are used under LGPLv3. Their original
copyright, license and third-party notices continue to apply. LGPL/GPL text in
LICENSES is supplied for those components, not as an alternative project license.

When distributing a built UI with Qt libraries:

- Retain the exact shipped packages' copyright, LGPL/GPL and third-party notices;
  include the LICENSES directory and NOTICE and identify the shipped versions.
- Keep PySide6/Qt as separate replaceable Python packages and shared libraries.
  Allow recipients to replace them with compatible modified versions. Do not
  bundle them into an opaque nonreplaceable executable without meeting the
  LGPL combined-work requirements.
- Do not prohibit modification of the LGPL components or reverse engineering
  for debugging modifications to those components. The project's noncommercial
  condition is not a restriction on exercising those LGPL rights.
- Supply corresponding source for the shipped LGPL components, including any
  changes/build material, through an LGPL-compliant route. An arbitrary link to
  an upstream homepage alone is not a complete binary-distribution compliance plan.
- Check any installation-information obligation for the actual delivery format.

The source repository does not bundle Qt binaries. A future executable release
needs its own exact-version dependency/source/notice package; this document is
not a certificate that an unbuilt release meets every requirement.

Sources: https://doc.qt.io/qtforpython-6/licenses.html and
https://www.gnu.org/licenses/lgpl-3.0.html .

## Other assets

NumPy, PyArrow, Pillow and optional PyAV retain their own notices. The current
video backend invokes user-supplied FFmpeg as a separate process; FFmpeg with
libx264 can be GPL-covered. Bundling that executable requires preserving its
own license/source obligations; it is not relicensed by the root LICENSE.
See https://ffmpeg.org/legal.html .

H-nets, Qwen/Gemma teacher weights, game videos, datasets and distillation outputs
have separate terms. License acknowledgements in tools record a user's decision;
they do not grant rights or verify those external terms. No pretrained weights,
FFmpeg executable or third-party Qt binary is bundled in the tracked repository.


## PCM16 audio codec

Capture/UI extras use SoundFile and a separately replaceable libsndfile shared
library. SoundFile has BSD-3-Clause terms; libsndfile uses LGPL-2.1-or-later.
Preserved texts: LICENSES/SoundFile-BSD-3-Clause.txt and
LICENSES/libsndfile-LGPL-2.1.txt (copied from installed SoundFile0.13.0).
No third-party binary is added to this repository. Keep these packages/shared
libraries replaceable. Any binary bundle must retain the exact shipped
component notices and provide the applicable corresponding source/build
material and LGPL modification/relinking rights. Future bundles must inventory
transitive codec libraries too; these two texts alone are not a complete binary
release compliance package. Project noncommercial terms do not restrict the
third-party component rights. This change neither statically links libsndfile
nor replaces the project's license.

Upstream component distribution guidance:
https://libsndfile.github.io/libsndfile/FAQ.html#q21--how-do-i-use-libsndfile-in-a-closed-source-or-commercial-program-and-comply-with-the-license
