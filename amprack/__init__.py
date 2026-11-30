"""Tanin -- real-time music rig: guitar, vocals with auto-tune, talkbox,
mixer, looper and recorder (piano planned).

The ASIO switch is set here, at the top of the package, because sounddevice
chooses which PortAudio build to load at *import* time and never revisits it.
Setting it inside engine.py worked only as long as nothing imported
sounddevice first; when something did, ASIO silently vanished from the device
list and the app quietly fell back to a 45 ms path. Setting it at package
import removes that ordering trap.
"""

import os

os.environ.setdefault("SD_ENABLE_ASIO", "1")
