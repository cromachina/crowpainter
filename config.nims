# begin Nimble config (version 2)
--noNimblePath
when withDir(thisDir(), system.fileExists("nimble.paths")):
  include "nimble.paths"
# end Nimble config
switch("mm", "atomicArc")
# switch("mm", "yrc")
switch("d", "ImGuiFileDialogEnable")
when defined(danger) or defined(release):
    switch("opt", "speed")
    switch("passC", "-march=native")