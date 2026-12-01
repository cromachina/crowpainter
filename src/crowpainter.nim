import imguin/sdl3_opengl
import opengl
import parazoa
import psutil
import psutil/common
import sdl3_nim as sdl

import std/deques
import std/locks
import std/logging
import std/math
import std/os
import std/paths
import std/sequtils
import std/sets
import std/strformat
import std/strutils
import std/sugar
import std/tables
import std/times
import std/typedthreads
import std/unicode
import std/with

import bbtree
import blendfuncs
import canvas
# import composite
import icons
import image_io
import option
import threadpool
import util

const scroll_zoom_levels = collect(newSeq):
    for x in countup(-28, 20):
        2.0 ^ (x.float / 4)
const default_zoom_level:int = 28

const font_file = staticRead("../lib/fonts/NotoSans/NotoSans.ttf")
const icon_file = staticRead("../lib/icons/icons.ttf")

def_numerical(ViewportId, int)
def_numerical(ProjectId, int)

type
    Tool = ref object of RootObj
        name: string

    DynamicsProperty = object
        enabled: bool
        ## Ordered control points by X to Y
        curve: BBTree[float, float]

    DynamicsProperties = object
        value: int
        pressure: DynamicsProperty
        tilt: DynamicsProperty
        speed: DynamicsProperty
        direction: DynamicsProperty
        stroke_randomness: DynamicsProperty
        stamp_randomness: DynamicsProperty

    Texture = ref object
        size: VectorI
        data: ref seq[MaskPixel]

    BrushProperties = object
        size: DynamicsProperties
        opacity: DynamicsProperties
        flow: DynamicsProperties
        roundness: DynamicsProperties
        softness: DynamicsProperties
        spacing: DynamicsProperties
        scatter: DynamicsProperties
        angle: DynamicsProperties
        antialias: bool
        max_alpha: bool
        shape: Texture
        texture: Texture

    Brush = ref object of Tool
        current: BrushProperties
        default: BrushProperties

    ## Composited canvas image data and associated UI handles.
    CompositeData = ref object
        composite: ref seq[ColorPixelArray]
        texture: GLuint
        pbo: GLuint

proc `=destroy`(composite: var type(CompositeData()[])) =
    composite.composite = nil
    glDeleteTextures(1, composite.texture.addr)
    glDeleteBuffers(1, composite.pbo.addr)

type
    ## Maintains the canvas states and UI views.
    Project = ref object
        id: ProjectId
        file_path: Path
        saved_to_disk: bool = false
        states: Deque[Canvas]
        canvas: Canvas
        current_index: int = 0
        next_id = 0.CanvasChangeId
        saved_id: Option[CanvasChangeId]
        composites: BBtree[TimelinePos, CompositeData]
        viewports: HashSet[ViewportId]
        timeline_pos = 0.TimelinePos

    ## Describes the display of a canvas.
    Viewport = ref object
        id: ViewportId
        project_id: ProjectId
        position: ImVec2
        zoom_level: int = default_zoom_level
        rotation: float = 0
        last_brush_pos: ImVec2
        panning: bool = false
        is_open: bool = true

    NewCanvasDialog = object
        show: bool
        name: string
        size: VectorI
        background_color: array[3, cfloat]
        background_transparent: bool

    RenameLayerDialog = object
        show: bool
        name: string

    StatusInfo = object
        last_update: float
        usage_mem: int
        free_mem: int
        system_mem: VirtualMemory
        disk_usage: int

    App = ref object
        running = true
        next_project_id = 1.ProjectId
        next_viewport_id = 0.ViewportId
        projects = newOrderedTable[ProjectId, Project]()
        viewports = newOrderedTable[ViewportId, Viewport]()
        recent_projects: Deque[Path]
        active_project: Project
        active_tool: Tool
        brush_fg_color: ColorRgbBytePixel
        brush_bg_color: ColorRgbBytePixel
        brush_transparency: bool
        new_canvas_dialog: NewCanvasDialog
        rename_layer_dialog: RenameLayerDialog
        file_dialog: ptr ImGuiFileDialog
        last_dir = "."
        checker_texture: GLuint
        checker_sampler: GLuint
        canvas_sampler: GLuint
        theme: cint
        show_layers = true
        show_status = true
        opacity_slider: cfloat
        drag_layer: Option[LayerId]
        ephemeral_edit = false
        status_info: StatusInfo

proc `=destroy`(app: var type(App()[])) =
    app.projects = nil
    app.viewports = nil
    app.active_project = nil
    app.active_tool = nil
    glDeleteTextures(1, app.checker_texture.addr)
    glDeleteSamplers(1, app.checker_sampler.addr)
    glDeleteSamplers(1, app.canvas_sampler.addr)
    IGFD_Destroy(app.file_dialog)

func `$`(v: ImVec2): string =
    &"{{{v.x}, {v.y}}}"

func vec2(x, y: float): ImVec2 =
    ImVec2(x:x, y:y)

func vec2(v: VectorI): ImVec2 =
    vec2(v.x.float, v.y.float)

func vec4(x, y, z, w: float): ImVec4 =
    ImVec4(x:x, y:y, z:z, w:w)

proc to_color(vec: ImVec4): ImU32 =
    igColorConvertFloat4ToU32(vec)

proc to_color(r, g, b, a: float): ImU32 =
    igColorConvertFloat4ToU32(vec4(r, g, b, a))

func `+`(a, b: ImVec2): ImVec2 =
    vec2(a.x + b.x, a.y + b.y)

func `-`(a, b: ImVec2): ImVec2 =
    vec2(a.x - b.x, a.y - b.y)

func `*`(a: ImVec2, b: float): ImVec2 =
    vec2(a.x * b, a.y * b)

func `*`(a: ImVec2, b: ImVec2): ImVec2 =
    vec2(a.x * b.x, a.y * b.y)

proc add_hsv(color: ImVec4, h, s, v: cfloat): ImVec4 =
    var hsv: ImVec4
    igColorConvertRGBtoHSV(color.x, color.y, color.z, hsv.x.addr, hsv.y.addr, hsv.z.addr)
    hsv.x = floorMod(hsv.x + h, 1.0)
    hsv.y = clamp(hsv.y + s, 0.cfloat .. 1.cfloat)
    hsv.z = clamp(hsv.z + v, 0.cfloat .. 1.cfloat)
    igColorConvertHSVtoRGB(hsv.x, hsv.y, hsv.z, result.x.addr, result.y.addr, result.z.addr)
    result.w = color.w

proc add_hsv_wrap(color: ImVec4, h, s, v: cfloat): ImVec4 =
    var hsv: ImVec4
    igColorConvertRGBtoHSV(color.x, color.y, color.z, hsv.x.addr, hsv.y.addr, hsv.z.addr)
    hsv.x = floorMod(hsv.x + h, 1.0)
    hsv.y = floorMod(hsv.y + s, 1.0)
    hsv.z = floorMod(hsv.z + v, 1.0)
    igColorConvertHSVtoRGB(hsv.x, hsv.y, hsv.z, result.x.addr, result.y.addr, result.z.addr)
    result.w = color.w

func add_rgb(color: ImVec4, r, g, b: cfloat): ImVec4 =
    result.x = clamp(color.x + r, 0.cfloat .. 1.cfloat)
    result.y = clamp(color.y + g, 0.cfloat .. 1.cfloat)
    result.z = clamp(color.z + b, 0.cfloat .. 1.cfloat)
    result.w = color.w

func add_rgb_wrap(color: ImVec4, r, g, b: cfloat): ImVec4 =
    result.x = floorMod(color.x + r, 1.0)
    result.y = floorMod(color.y + g, 1.0)
    result.z = floorMod(color.z + b, 1.0)
    result.w = color.w

const IM_COL32_WHITE = 0xffffffff.ImU32

func make_filter(filter: tuple[name:string, exts:seq[string]]): string =
    let
        dotted = filter.exts.map((e) => "." & e)
        exts_reg = join(dotted, ",")
        exts_label = join(dotted, " ")
    return fmt"{filter.name} ({exts_label}){{{exts_reg}}}"

func make_all_filter(file_filters: seq[tuple[name:string, exts:seq[string]]]): string =
    let exts = file_filters.map((f) => f.exts).concat().map((e) => "." & e).join(",")
    return fmt"Image files (*){{{exts}}}"

const file_filters = @[
    ("Crowpainter", @["crow"]),
    ("PNG", @["png"]),
    ("JPEG", @["jpg", "jpeg"]),
    ("Photoshop", @["psd", "psb"]),
    ("Targa", @["tga"]),
    ("Bitmap", @["bmp"]),
]

const save_filters = file_filters.map(make_filter).join(",")
const open_filters = fmt"{make_all_filter(file_filters)},{save_filters}"

## HACK workaround for some bug where pushing an empty string
## into another of zero length causes invalid memory.
func copy_into_str(dst: var string, src: string) =
    dst.setLen(0)
    if src.len > 0:
        dst.add(src)
    else:
        dst.add('\0')

proc check_sdl(result: bool): void =
    if not result:
        quit(&"SDL Error: {SDL_GetError()}", -1)

# TODO: Not correct for actual 2D tile layouts; Only linearly converts to tiles.
proc parellel_convert[A, B](pool: ThreadPool, res: ref seq[A], data: ref seq[B]) =
    var futures = newSeq[Future]()
    when A is ColorPixelArray and B is util.Color[byte]:
        var res2 = cast[ptr UncheckedArray[ColorPixel]](res[][0].addr)
        for (first, last) in chunks(data[], data[].len div pool.get_worker_count):
            capture first, last:
                futures.add(pool.submit(() => convert(res2.toOpenArray(first, last), data[].toOpenArray(first, last))))
    elif A is util.Color[byte] and B is ColorPixelArray:
        var data2 = cast[ptr UncheckedArray[ColorPixel]](data[][0].addr)
        for (first, last) in chunks(res[], res[].len div pool.get_worker_count):
            capture first, last:
                futures.add(pool.submit(() => convert(res[].toOpenArray(first, last), data2.toOpenArray(first, last))))
    else:
        for (first, last) in chunks(res[], res[].len div pool.get_worker_count):
            capture first, last:
                futures.add(pool.submit(() => convert(res[].toOpenArray(first, last), data[].toOpenArray(first, last))))
    wait_all(futures)

proc create_texture(): GLuint =
    var texture: GLuint
    glGenTextures(1, texture.addr)
    return texture

proc create_pixel_buffer_object(): GLuint =
    var pbo: GLuint
    glGenBuffers(1, pbo.addr)
    return pbo

proc create_checker_sampler(): GLuint =
    var sampler: GLuint
    glGenSamplers(1, sampler.addr)
    # glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    # glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glSamplerParameterf(sampler, GL_TEXTURE_LOD_BIAS, -0.5)
    return sampler

proc create_canvas_sampler(): GLuint =
    var sampler: GLuint
    glGenSamplers(1, sampler.addr)
    glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glSamplerParameterf(sampler, GL_TEXTURE_LOD_BIAS, -0.5)
    return sampler

const CHECKER_SIZE = 32

proc set_checker_texture(texture: GLuint, color1, color2: uint8) =
    let size = CHECKER_SIZE
    var data: seq[ColorBytePixel]
    data.setLen(size * size * 4)
    let color1 = ColorBytePixel(r: color1, g: color1, b: color1, a: 255)
    let color2 = ColorBytePixel(r: color2, g: color2, b: color2, a: 255)
    let j = size * size * 2
    let sizex = size * 2
    for y in 0 ..< size:
        for x in 0 ..< size:
            let i = y * sizex + x
            data[i] = color1
            data[i + size] = color2
            data[j + i] = color2
            data[j + i + size] = color1
    glBindTexture(GL_TEXTURE_2D, texture)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB.GLint, (size * 2).GLsizei, (size * 2).GLsizei, 0, GL_RGBA, GL_UNSIGNED_BYTE, data[0].addr)
    glGenerateMipmap(GL_TEXTURE_2D)

proc set_checker_texture(texture: GLuint, color1, color2: float) =
    set_checker_texture(texture, (color1 * 255).uint8, (color2 * 255).uint8)

proc checker_setup_callback(drawlist: ptr ImDrawList, drawcmd: ptr ImDrawCmd): void {.cdecl.} =
    var app = cast[ptr App](drawcmd.UserCallbackData)
    glBindSampler(0, app[].checker_sampler)

proc canvas_setup_callback(drawlist: ptr ImDrawList, drawcmd: ptr ImDrawCmd): void {.cdecl.} =
    var app = cast[ptr App](drawcmd.UserCallbackData)
    glBindSampler(0, app[].canvas_sampler)

func to_ImTextureRef(texture: GLuint): ImTextureRef =
    ImTextureRef(internal_TexData: nil, internal_TexID: cast[ImTextureID](texture))

proc draw_checker_quad(drawlist: ptr ImDrawList, texture: ImTextureRef, center, size: Imvec2, angle: float) =
    let
        checker_size = 1 / CHECKER_SIZE
        cos_a = cos(angle)
        sin_a = sin(angle)
        p0 = center + igImRotate(vec2(-size.x, -size.y) * 0.5, cos_a, sin_a)
        p1 = center + igImRotate(vec2(size.x, -size.y) * 0.5, cos_a, sin_a)
        p2 = center + igImRotate(vec2(size.x, size.y) * 0.5, cos_a, sin_a)
        p3 = center + igImRotate(vec2(-size.x, size.y) * 0.5, cos_a, sin_a)
        uv0 = vec2(0, 0)
        uv1 = vec2(1, 0) * size * checker_size
        uv2 = vec2(1, 1) * size * checker_size
        uv3 = vec2(0, 1) * size * checker_size
    ImDrawList_AddImageQuad(drawlist, texture, p0, p1, p2, p3, uv0, uv1, uv2, uv3, IM_COL32_WHITE)

# Rotated quad:
# https://github.com/ocornut/imgui/issues/1982#issuecomment-408834301
proc draw_quad(drawlist: ptr ImDrawList, texture: ImTextureRef, center, size: Imvec2, angle: float) =
    let
        cos_a = cos(angle)
        sin_a = sin(angle)
        p0 = center + igImRotate(vec2(-size.x, -size.y) * 0.5, cos_a, sin_a)
        p1 = center + igImRotate(vec2(size.x, -size.y) * 0.5, cos_a, sin_a)
        p2 = center + igImRotate(vec2(size.x, size.y) * 0.5, cos_a, sin_a)
        p3 = center + igImRotate(vec2(-size.x, size.y) * 0.5, cos_a, sin_a)
        uv0 = vec2(0, 0)
        uv1 = vec2(1, 0)
        uv2 = vec2(1, 1)
        uv3 = vec2(0, 1)
    ImDrawList_AddImageQuad(drawlist, texture, p0, p1, p2, p3, uv0, uv1, uv2, uv3, IM_COL32_WHITE)

proc same_line(start_x: cfloat = 0, spacing:cfloat = -1) =
    igSameLine(start_x, spacing)

func glyph(rune: Rune): cstring =
    ($rune).cstring

proc toggle_button(icon: Rune, tooltip: string, active: bool): bool =
    let style = igGetStyle()
    if not active:
        igPushStyleColor_Vec4(ImGui_Col_Text.ImGuiCol, add_hsv_wrap(style[].Colors[ImGui_Col_Text.int], 0, 0, -0.5))
        igPushStyleColor_Vec4(ImGui_Col_Button.ImGuiCol, add_hsv(style[].Colors[ImGui_Col_Button.int], 0, -1, -0.5))
        igPushStyleColor_Vec4(ImGui_Col_ButtonActive.ImGuiCol, add_hsv(style[].Colors[ImGui_Col_ButtonActive.int], 0, -1, -0.5))
        igPushStyleColor_Vec4(ImGui_Col_ButtonHovered.ImGuiCol, add_hsv(style[].Colors[ImGui_Col_ButtonHovered.int], 0, -1, -0.5))
    result = igButtonEx(icon.glyph, vec2(0, 0), ImGui_ButtonFlags_PressedOnClick.ImGuiButtonFlags)
    if not active:
        igPopStyleColor(4)
    if tooltip.len != 0:
        igSetItemTooltip(tooltip.cstring)

proc simple_button(icon: Rune, tooltip: string): bool =
    result = igButtonEx(icon.glyph, vec2(0, 0), ImGui_ButtonFlags_None.ImGuiButtonFlags)
    igSetItemTooltip(tooltip.cstring)

proc update_texture(composite_data: CompositeData, pixel_size, composite_tile_size, tile_offset, offset_size: VectorI) =
    glBindTexture(GL_TEXTURE_2D, composite_data.texture)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, composite_data.pbo)
    var data = cast[ptr UncheckedArray[ColorBytePixel]](glMapBuffer(GL_PIXEL_UNPACK_BUFFER, GL_WRITE_ONLY))
    if data != nil:
        for tile_y in countup(tile_offset.y, tile_offset.y + offset_size.y - 1):
            for tile_x in countup(tile_offset.x, tile_offset.x + offset_size.x - 1):
                let tile_i = tile_y * composite_tile_size.x + tile_x
                let tile = composite_data.composite[tile_i]
                for y in 0 ..< TILE_SIZE:
                    let data_y = tile_y * TILE_SIZE + y
                    if data_y >= pixel_size.y:
                        continue
                    for x in 0 ..< TILE_SIZE:
                        let data_x = tile_x * TILE_SIZE + x
                        if data_x >= pixel_size.x:
                            break
                        let data_i = data_y * pixel_size.x + data_x
                        let i = y * TILE_SIZE + x
                        convert(data[data_i], tile[i])
        discard glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER)
    else:
        echo "update_texture: NO DATA!"
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, pixel_size.x.GLsizei, pixel_size.y.GLsizei, GL_RGBA, GL_UNSIGNED_BYTE, nil)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
    glGenerateMipmap(GL_TEXTURE_2D)

proc resize_texture(composite_data: CompositeData, pixel_size: VectorI) =
    glBindTexture(GL_TEXTURE_2D, composite_data.texture)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA.GLint, pixel_size.x.GLsizei, pixel_size.y.GLsizei, 0, GL_RGBA, GL_UNSIGNED_BYTE, nil)
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, composite_data.pbo)
    glBufferData(GL_PIXEL_UNPACK_BUFFER, pixel_size.x * pixel_size.y * 4, nil, GL_STREAM_DRAW)

func is_saved(project: Project): bool =
    project.saved_id == some(project.canvas.change_id)

func set_saved(project: Project) =
    project.saved_id = some(project.canvas.change_id)

func push_canvas(project: Project, stack_limit: int = 100) =
    project.canvas.change_id = project.next_id
    project.next_id += 1
    if project.states.len > 0:
        let last_index = project.states.len - 1
        if project.current_index < last_index:
            project.states.shrink(fromLast = last_index - project.current_index)
    project.states.addLast(project.canvas)
    if project.states.len > stack_limit:
        project.states.shrink(fromFirst = project.states.len() - stack_limit)
    project.current_index = project.states.len() - 1

func get_next_viewport_id(app: App): ViewportId =
    result = app.next_viewport_id
    app.next_viewport_id += 1

func get_next_project_id(app: App): ProjectId =
    result = app.next_project_id
    app.next_project_id += 1

proc new_project(app: App, name: string, pixel_size: VectorI) =
    var project = new Project
    project.canvas = new_blank_canvas(pixel_size)
    var viewport = new Viewport
    var composite = new CompositeData
    composite.composite = new_tile_array[ColorPixelArray](pixel_size)
    composite.texture = create_texture()
    composite.pbo = create_pixel_buffer_object()
    resize_texture(composite, pixel_size)
    let tile_size = get_tiles_size(pixel_size)
    update_texture(composite, pixel_size, tile_size, VectorI(x:0, y:0), tile_size - VectorI(x:1, y:1))
    viewport.id = app.get_next_viewport_id()
    project.id = app.get_next_project_id()
    viewport.project_id = project.id
    project.file_path = Path(name)
    project.viewports.incl(viewport.id)
    project.composites = project.composites.add(0.TimelinePos, composite)
    app.projects[project.id] = project
    app.viewports[viewport.id] = viewport
    app.active_project = project

func do_canvas_operation(app: App, operation: proc (canvas: Canvas): Canvas {.noSideEffect.}) =
    var project = app.active_project
    if project.isNil:
        return
    project.push_canvas()
    project.canvas = operation(project.canvas)

func new_layer(app: App) =
    app.do_canvas_operation(canvas.new_layer)

func new_group(app: App) =
    app.do_canvas_operation(canvas.new_group)

func delete_layers(app: App) =
    app.do_canvas_operation(canvas.delete_layers)

func set_blend_mode(app: App, mode: BlendMode) =
    let op = proc (canvas: Canvas): Canvas {.noSideEffect.} =
        canvas.set_blend_mode(mode)
    app.do_canvas_operation(op)

func toggle_clipping(app: App) =
    app.do_canvas_operation(canvas.toggle_clipping)

func toggle_lock_alpha(app: App) =
    app.do_canvas_operation(canvas.toggle_lock_alpha)

func toggle_lock_draw(app: App) =
    app.do_canvas_operation(canvas.toggle_lock_draw)

func toggle_lock_move(app: App) =
    app.do_canvas_operation(canvas.toggle_lock_move)

func toggle_lock_all(app: App) =
    app.do_canvas_operation(canvas.toggle_lock_all)

proc draw_open_dialog(app: App) =
    if IGFD_DisplayDialog(app.file_dialog, "open-dialog", ImGui_WindowFlags_NoCollapse.ImGuiWindowFlags, vec2(500, 400), vec2(10000, 10000)):
        defer: IGFD_CloseDialog(app.file_dialog)
        if IGFD_IsOk(app.file_dialog):
            var sel = IGFD_GetSelection(app.file_dialog, IGFD_ResultMode_AddIfNoFileExt.IGFD_ResultMode)
            defer: IGFD_Selection_DestroyContent(sel.addr)
            let table = cast[ptr UncheckedArray[IGFD_Selection_Pair]](sel.table)
            for i in 0 ..< sel.count:
                echo fmt"{table[i].fileName}; {table[i].filePathName}"

proc draw_save_dialog(app: App) =
    if IGFD_DisplayDialog(app.file_dialog, "save-dialog", ImGui_WindowFlags_NoCollapse.ImGuiWindowFlags, vec2(500, 400), vec2(10000, 10000)):
        defer: IGFD_CloseDialog(app.file_dialog)
        if IGFD_IsOk(app.file_dialog):
            var file_name: cstring
            file_name = IGFD_GetFilePathName(app.file_dialog, IGFD_ResultMode_AddIfNoFileExt.IGFD_ResultMode)
            echo file_name

proc draw_new_canvas_dialog(app: App) =
    let id = "New Canvas###new-canvas-dialog"
    if app.new_canvas_dialog.show:
        igOpenPopup_Str(id.cstring, ImGui_PopupFlags_None.ImGuiPopupFlags)
        app.new_canvas_dialog.show = false
    var center = igGetMainViewport().ImGuiViewport_GetCenter()
    igSetNextWindowPos(center, ImGui_Cond_Appearing.ImGuiCond, vec2(0.5, 0.5))
    if igBeginPopupModal(id.cstring, nil, (ImGui_WindowFlags_AlwaysAutoResize).ImGuiWindowFlags):
        var name = app.new_canvas_dialog.name.cstring
        igInputTextWithHint("File Name", "Canvas name cannot be empty", name, 255, ImGui_InputTextFlags_None.ImGuiInputTextFlags, nil, nil)
        igInputInt("Width", cast[ptr cint](app.new_canvas_dialog.size.x.addr), 10, 100, ImGui_InputTextFlags_CharsDecimal.ImGuiInputTextFlags)
        igInputInt("Height", cast[ptr cint](app.new_canvas_dialog.size.y.addr), 10, 100, ImGui_InputTextFlags_CharsDecimal.ImGuiInputTextFlags)
        igColorEdit3("Background", app.new_canvas_dialog.background_color, ImGui_ColorEditFlags_NoInputs.ImGuiColorEditFlags)
        igCheckbox("Transparent Background", app.new_canvas_dialog.background_transparent.addr)
        let width = igCalcTextSize("Cancel", nil, false, -1).x * 2
        igBeginGroup()
        if igButton("OK", vec2(width, 0)) or igIsKeyPressed_Bool(ImGui_Key_Enter, false):
            let name_len = name.nimCStrLen()
            if name_len != 0:
                igCloseCurrentPopup()
                app.new_canvas_dialog.name.setLen(name_len)
                app.new_project($name, app.new_canvas_dialog.size)
        same_line()
        if igButton("Cancel", vec2(width, 0)) or igIsKeyPressed_Bool(ImGui_Key_Escape, false):
            igCloseCurrentPopup()
        igEndGroup()
        igEndPopup()

proc draw_rename_layer_dialog(app: App) =
    let id = "Rename Layer###rename-layer-dialog"
    if app.rename_layer_dialog.show:
        igOpenPopup_Str(id.cstring, ImGui_PopupFlags_None.ImGuiPopupFlags)
        app.rename_layer_dialog.show = false
    var center = igGetMainViewport().ImGuiViewport_GetCenter()
    igSetNextWindowPos(center, ImGui_Cond_Appearing.ImGuiCond, vec2(0.5, 0.5))
    if igBeginPopupModal(id.cstring, nil, (ImGui_WindowFlags_AlwaysAutoResize).ImGuiWindowFlags):
        var name = app.rename_layer_dialog.name.cstring
        igInputText("Layer Name", name, 255, ImGui_InputTextFlags_None.ImGuiInputTextFlags, nil, nil)
        igBeginGroup()
        let width = igCalcTextSize("Cancel", nil, false, -1).x * 2
        if igButton("OK", vec2(width, 0)) or igIsKeyPressed_Bool(ImGui_Key_Enter, false):
            igCloseCurrentPopup()
            let project = app.active_project
            var maybe_layer = project.canvas.get(project.canvas.selected_layer)
            case maybe_layer
            of Some(layer):
                app.rename_layer_dialog.name.setLen(name.nimCStrLen())
                let new_name = $name
                if new_name != layer.name:
                    layer.name = new_name
                    project.canvas.update(layer)
                    project.push_canvas()
            of None: discard
        same_line()
        if igButton("Cancel", vec2(width, 0)) or igIsKeyPressed_Bool(ImGui_Key_Escape, false):
            igCloseCurrentPopup()
        igEndGroup()
        igEndPopup()

func get_zoom_factor(level: int): float =
    scroll_zoom_levels[clamp(level, 0, scroll_zoom_levels.len - 1)]

proc draw_viewport(app: App, viewport: Viewport) =
    let project = app.projects[viewport.project_id]
    igSetNextWindowSize(vec2(400, 400), ImGui_Cond_Once.ImGuiCond)
    let flags = if project.is_saved(): ImGui_WindowFlags_None else: ImGui_WindowFlags_UnsavedDocument
    if igBegin(fmt"{project.file_path}###{viewport.id.int}".cstring, viewport.is_open.addr, flags.ImGuiWindowFlags):
        if igIsWindowFocused(ImGui_FocusedFlags_None.ImGuiFocusedFlags):
            app.active_project = project
        let
            win_center = igGetWindowPos() + igGetWindowSize() * 0.5
            scale = get_zoom_factor(viewport.zoom_level)
            angle = viewport.rotation
            offset = igImTrunc_Vec2(win_center + viewport.position)
            canvas_size = igImTrunc_Vec2(vec2(project.canvas.size) * scale)
            composite = project.composites.get(project.timeline_pos)
        case composite
        of Some(comp):
            let drawlist = igGetWindowDrawList()
            # if transparent background:
            ImDrawList_AddCallback(drawlist, checker_setup_callback, app.addr, sizeof(app.addr).csize_t)
            draw_checker_quad(drawlist, to_ImTextureRef(app.checker_texture), offset, canvas_size, angle)
            ImDrawList_AddCallback(drawlist, canvas_setup_callback, app.addr, sizeof(app.addr).csize_t)
            draw_quad(drawlist, to_ImTextureRef(comp.texture), offset, canvas_size, angle)
            ImDrawList_AddCallback(drawlist, igGetPlatformIO_Nil().DrawCallback_ResetRenderState, nil, 0)
        of None: discard
    igEnd()

proc close_viewport(app: App, viewport: Viewport) =
    var project = app.projects[viewport.project_id]
    if project.viewports.len == 1 and not project.is_saved():
        # show save query
        discard
    # else:
    # Delete viewport
    project.viewports.excl(viewport.id)
    app.viewports.del(viewport.id)
    if project.viewports.len == 0:
        app.projects.del(project.id)
    # Switch to next viewport. Probably need to get window from imgui
    if app.viewports.len > 0:
        for viewport in app.viewports.values:
            app.active_project = app.projects[viewport.project_id]
    else:
        app.active_project = nil

proc draw_viewports(app: App) =
    var to_close: seq[Viewport]
    igPushID_Str("viewports")
    for viewport in app.viewports.mvalues:
        app.draw_viewport(viewport)
        if not viewport.is_open:
            to_close.add(viewport)
    igPopId()
    for viewport in to_close:
        app.close_viewport(viewport)

const drag_drop_key = "layer-drag-op"

proc layer_drop_target(app: App, project: Project, id: string, height: cfloat, operation: proc ()) =
    igInvisibleButton(fmt"###layer-drop-{id}".cstring, vec2(-1, height), ImGui_ButtonFlags_None.ImGuiButtonFlags)
    if igBeginDragDropTarget():
        if igAcceptDragDropPayload(drag_drop_key, ImGui_DragDropFlags_None.ImGuiDragDropFlags) != nil:
            operation()
            project.push_canvas()
            app.drag_layer = None()
        igEndDragDropTarget()

proc draw_layer_item(app: App, project: Project, layer_id: LayerId, visible_parent: bool = true, depth: int = 0) =
    var layer = project.canvas.get(layer_id)
    let id = layer.id.int
    let button_flags = ImGui_ButtonFlags_PressedOnClick
    let indent = 20.0 * depth.cfloat
    let style = igGetStyle()
    let rounding = style[].FrameRounding
    let border_size = style[].FrameBorderSize
    let spacing = style[].ItemInnerSpacing
    var start = igGetCursorScreenPos()
    let drawlist = igGetWindowDrawList()
    var is_selected_layer = case project.canvas.selected_layer
        of Some(sel_layer_id):
            sel_layer_id == layer_id
        else: false
    drawlist.ImDrawList_ChannelsSplit(2)
    drawlist.ImDrawList_ChannelsSetCurrent(1)

    # Draw layer info and buttons
    if indent > 0:
        igIndent(indent)

    let active_visible = layer.visible and visible_parent
    let icon = if layer.visible: ICON_VISIBILITY else: ICON_REMOVE
    igBeginGroup()
    igPushID_Int(layer_id.cint)
    if toggle_button(icon, "", active_visible):
        layer.visible = not layer.visible
        project.canvas.update(layer)
    igPopID()

    igText(if is_selected_layer: ICON_PENCIL.glyph else: "".cstring)
    igEndGroup()
    same_line()

    case layer
    of Group(group):
        let arrow_dir = if group.open: ImGui_Dir_Down else: ImGuiDir_Right
        if igArrowButton(fmt"###group-open-{id}".cstring, arrow_dir.ImGuiDir):
            group.open = not group.open
            project.canvas.update(layer)
    else:
        igDummy(vec2(20, -1))
    same_line()

    igBeginGroup()
    igPushStyleVar_Y(ImGui_StyleVar_ItemSpacing.ImGuiStyleVar, 0.0)
    igText(layer.name.cstring)
    let font_size = igGetFontSize() * 0.75
    igBeginGroup()
    igPushFont(nil, font_size)
    igText(get_blend_mode_name(layer.blend_mode).cstring)
    igText(fmt"{opacity_to_view(layer.opacity).int}%%".cstring)
    igPopFont()
    igEndGroup()
    if layer.lock_alpha or layer.lock_draw or layer.lock_move or layer.lock_all:
        same_line()
        igText(ICON_LOCK.glyph)
    igPopStyleVar(1)
    igEndGroup()

    if indent > 0:
        igUnIndent(indent)

    drawlist.ImDrawList_ChannelsSetCurrent(0)
    var cur_end = igGetCursorScreenPos()
    var height = cur_end.y - start.y

    igSetCursorScreenPos(start)
    igSetNextItemAllowOverlap()
    igInvisibleButton(fmt"###layer-node-{id}".cstring, vec2(-1, height), button_flags.ImGuiButtonFlags)
    if igBeginDragDropSource(ImGui_DragDropFlags_None.ImGuiDragDropFlags):
        igSetDragDropPayload(drag_drop_key.cstring, nil, 0, ImGui_Cond_None.ImGuiCond)
        app.drag_layer = some(layer_id)
        igText(ICON_LAYER.glyph)
        igEndDragDropSource()

    # Draw background
    var factor = 0.0
    if layer_id in project.canvas.multi_selected_layers:
        factor += 0.3
    if is_selected_layer:
        factor += 0.3
    if igIsItemHovered(ImGui_HoveredFlags_None.ImguiHoveredFlags):
        factor += 0.2
        if igIsMouseDoubleClicked_Nil(ImGui_MouseButton_Left.ImGuiMouseButton):
            app.rename_layer_dialog.show = true
            app.rename_layer_dialog.name = newStringOfCap(256)
            app.rename_layer_dialog.name.setLen(0)
            ## HACK workaround for some bug where pushing an empty string
            ## into another of zero length causes invalid memory.
            if layer.name.len > 0:
                app.rename_layer_dialog.name.add(layer.name)
            else:
                app.rename_layer_dialog.name.add('\0')
        elif igIsMouseReleased_Nil(ImGui_MouseButton_Left.ImGuiMouseButton):
            if igIsKeyDown_Nil(ImGui_Mod_Ctrl):
                project.canvas = multi_select_layer(project.canvas, layer_id)
            elif igIsKeyDown_Nil(ImGui_Mod_Shift):
                project.canvas = range_select_layer(project.canvas, layer_id)
            else:
                project.canvas = single_select_layer(project.canvas, layer_id)
        if igIsMouseDown_Nil(ImGui_MouseButton_Left.ImGuiMouseButton):
            factor += 0.2
    var rect_min = igGetItemRectMin()
    rect_min.x += indent
    let rect_max = igGetItemRectMax()
    var color = igImLerp_Vec4(igGetStyleColorVec4(ImGui_Col_FrameBg.ImGuiCol)[], igGetStyleColorVec4(ImGui_Col_FrameBgActive.ImGuiCol)[], factor)
    drawlist.ImDrawList_AddRectFilled(rect_min, rect_max, to_color(color), rounding, ImDrawFlags_None.ImDrawFlags)
    if layer_id in project.canvas.multi_selected_layers:
        let border_factor = if is_selected_layer: 1.0 else: 0.25
        let border_color = igImLerp_Vec4(color, igGetStyleColorVec4(ImGui_Col_ButtonHovered.ImGuiCol)[], border_factor)
        drawlist.ImDrawList_AddRect(rect_min, rect_max, to_color(border_color), rounding, border_size, ImDrawFlags_None.ImDrawFlags)

    # Draw drag drop indicators.
    case app.drag_layer
    of Some(drag_layer):
        let source_layer_id = drag_layer
        if project.canvas.check_move_valid(source_layer_id, layer_id):
            igSetCursorScreenPos(start)
            igPushStyleVarY(ImGui_StyleVar_ItemSpacing.ImGuiStyleVar, 0)
            case layer
            of Group(group):
                let drop_height = height / 3
                app.layer_drop_target(project, fmt"top-{id}", drop_height, proc () =
                    project.canvas = project.canvas.move_layers_above(source_layer_id, layer_id)
                )
                app.layer_drop_target(project, fmt"mid-{id}", drop_height, proc () =
                    project.canvas = project.canvas.move_layers_to_group(source_layer_id, layer_id)
                )
                app.layer_drop_target(project, fmt"bot-{id}", drop_height, proc () =
                    project.canvas = project.canvas.move_layers_below(source_layer_id, layer_id)
                )
            else:
                let drop_height = height / 2
                app.layer_drop_target(project, fmt"top-{id}", drop_height, proc () =
                    project.canvas = project.canvas.move_layers_above(source_layer_id, layer_id)
                )
                app.layer_drop_target(project, fmt"bot-{id}", drop_height, proc () =
                    project.canvas = project.canvas.move_layers_below(source_layer_id, layer_id)
                )
            igPopStyleVar(1)
            igSetCursorScreenPos(start)
            igDummy(vec2(-1, height))
    else: discard

    drawlist.ImDrawList_ChannelsMerge()

    case layer
    of Group(group):
        if group.open:
            for layer in view_order_group_layers_iter(project.canvas, group):
                draw_layer_item(app, project, layer.id, active_visible, depth + 1)
    else: discard

func get_current_layer(project: Project): tuple[layer: Layer, valid: bool] =
    if project == nil:
        return (Layer(), false)
    case project.canvas.selected_layer
    of Some(layer_id):
        return (project.canvas.get(layer_id), true)
    of None:
        return (Layer(), false)

proc draw_layer_edit_panel(app: App) =
    let project = app.active_project
    var res = get_current_layer(project)
    var layer = res.layer
    var no_project_disabled = project == nil
    var layer_edit_disabled = project == nil or not res.valid

    igBeginDisabled(no_project_disabled)
    igBeginDisabled(layer_edit_disabled)

    let combo_flags = ImGui_ComboFlags_HeightLargest
    if igBeginCombo("Mode", get_blend_mode_name(layer.blend_mode).cstring, combo_flags.ImGuiComboFlags):
        for mode in BlendMode.items:
            if mode == BlendMode.PASS and not layer.is_group():
                continue
            let selected = mode == layer.blend_mode
            if igSelectable_Bool(get_blend_mode_name(mode).cstring, selected, ImGui_SelectableFlags_None.ImGuiSelectableFlags, vec2(0, 0)):
                app.set_blend_mode(mode)
            if selected:
                igSetItemDefaultFocus()
        igEndCombo()

    app.opacity_slider = opacity_to_view(layer.opacity)
    if igSliderFloat("Opacity", app.opacity_slider.addr, 0, 100, "%.0f", ImGui_SliderFlags_AlwaysClamp.ImGuiSliderFlags):
        layer.opacity = view_to_opacity(app.opacity_slider.float)
        if app.ephemeral_edit:
            project.canvas.update(layer)
    if igIsItemActivated():
        app.ephemeral_edit = true
        project.canvas.update(layer)
        project.push_canvas()
    if igIsItemDeactivatedAfterEdit():
        app.ephemeral_edit = false

    if toggle_button(ICON_CLIP, "Clipping layer", layer.clipping):
        app.toggle_clipping()
    same_line()
    igSeparatorEx(ImGui_SeparatorFlags_Vertical.ImGuiSeparatorFlags, 1)
    same_line()
    if toggle_button(ICON_ALPHA, "Lock opacity", layer.lock_alpha):
        app.toggle_lock_alpha()
    same_line()
    if toggle_button(ICON_PENCIL, "Lock drawing", layer.lock_draw):
        app.toggle_lock_draw()
    same_line()
    if toggle_button(ICON_MOVE, "Lock moving", layer.lock_move):
        app.toggle_lock_move()
    same_line()
    if toggle_button(ICON_LOCK, "Lock all", layer.lock_all):
        app.toggle_lock_all()

    igEndDisabled()

    igSeparator()

    if simple_button(ICON_LAYER, "New layer"):
        app.new_layer()
    same_line()
    if simple_button(ICON_GROUP, "New group"):
        app.new_group()
    same_line()

    igBeginDisabled(layer_edit_disabled)
    if simple_button(ICON_MASK, "Add mask"):
        discard
    same_line()
    if simple_button(ICON_ERASER, "Erase selected layers"):
        discard

    if simple_button(ICON_TRANSFER_DOWN, "Transfer layers down"):
        discard
    same_line()
    if simple_button(ICON_MERGE, "Merge selected layers"):
        discard
    same_line()
    if simple_button(ICON_APPLY_MASK, "Apply mask"):
        discard
    same_line()
    if simple_button(ICON_DELETE, "Delete selected layers"):
        app.delete_layers()
    igEndDisabled()

    igEndDisabled()

    igSeparator()

proc draw_layers_list(app: App) =
    if app.show_layers:
        if igBegin("Layers###layers-panel", nil, (ImGui_WindowFlags_None).ImGuiWindowFlags):
            app.draw_layer_edit_panel()
            if igBeginChild_Str("###layers-list", vec2(0, 0), ImGui_ChildFlags_None.ImGuiChildFlags, ImGui_WindowFlags_None.ImGuiWindowFlags):
                let project = app.active_project
                if not project.isNil:
                    for layer in view_order_group_layers_iter(project.canvas):
                        draw_layer_item(app, project, layer.id)
            igEndChild()
        igEnd()

proc set_theme(app: App) =
    var style = igGetStyle()
    case app.theme
    of 0: igStyleColorsDark(style)
    of 1: igStyleColorsLight(style)
    of 2: igStyleColorsClassic(style)
    else: discard

func get_new_canvas_name(app: App): string =
    fmt"New Canvas {app.next_project_id.int}"

proc draw_menu_bar(app: App) =
    if igBeginMainMenuBar():
        if igBeginMenu("File", true):
            var want_save_as = false
            if igMenuItem_Bool("New ...", nil, false, true):
                app.new_canvas_dialog.show = true
                copy_into_str(app.new_canvas_dialog.name, app.get_new_canvas_name())
            if igMenuItem_Bool("Open ...", nil, false, true):
                var config = IGFD_FileDialog_Config_Get()
                config.path = app.last_dir.cstring
                config.countSelectionMax = 0
                config.flags = (ImGui_FileDialogFlags_Modal or
                    ImGui_FileDialogFlags_ShowDevicesButton or
                    ImGui_FileDialogFlags_CaseInsensitiveExtentionFiltering).ImGuiFileDialogFlags
                IGFD_OpenDialog(app.file_dialog,
                    "open-dialog",
                    "Open",
                    open_filters,
                    config)
            # TODO Check if there is something in the clipboard to enable or disable this:
            if igMenuItem_Bool("New from Clipboard ...", nil, false, true):
                discard
            if igMenuItem_Bool("Save ...", nil, false, true):
                # TODO Check if current viewport.canvas has a save path
                # Save if it does else run save dialog.
                want_save_as = true
            if igMenuItem_Bool("Save As...", nil, false, true) or want_save_as:
                var config = IGFD_FileDialog_Config_Get()
                config.path = app.last_dir.cstring
                config.countSelectionMax = 1
                config.flags = (ImGui_FileDialogFlags_Modal or
                    ImGui_FileDialogFlags_ShowDevicesButton or
                    ImGui_FileDialogFlags_CaseInsensitiveExtentionFiltering).ImGuiFileDialogFlags
                IGFD_OpenDialog(app.file_dialog,
                    "save-dialog",
                    "Save",
                    save_filters,
                    config)
            if igMenuItem_Bool("Close ...", nil, false, true):
                discard
            if igMenuItem_Bool("Exit ...", nil, false, true):
                app.running = false
            igEndMenu()
        if igBeginMenu("Edit", true):
            igEndMenu()
        if igBeginMenu("Canvas", true):
            igEndMenu()
        if igBeginMenu("Layer", true):
            igEndMenu()
        if igBeginMenu("Selection", true):
            igEndMenu()
        if igBeginMenu("View", true):
            igEndMenu()
        if igBeginMenu("Window", true):
            if igRadioButton_IntPtr("Dark Theme", app.theme.addr, 0):
                app.set_theme()
            if igRadioButton_IntPtr("Light Theme", app.theme.addr, 1):
                app.set_theme()
            if igRadioButton_IntPtr("Classic Theme", app.theme.addr, 2):
                app.set_theme()
            igCheckBox("Show Layers", app.show_layers.addr)
            igCheckBox("Show Status", app.show_status.addr)
            igEndMenu()
        igEndMainMenuBar()

proc draw_status(app: App) =
    if app.show_status:
        if igBeginViewportSideBar("Status", igGetMainViewport(), ImGui_Dir_Down, 30, ImGui_WindowFlags_AlwaysAutoResize.ImGuiWindowFlags):
            let now = epochTime()
            if app.status_info.last_update + 1.0 <= now:
                app.status_info.last_update = now
                app.status_info.usage_mem = getOccupiedSharedMem()
                app.status_info.free_mem = getFreeSharedMem()
                app.status_info.system_mem = psutil.virtual_memory()
            let current_usage = app.status_info.usage_mem.float
            let total_mem = app.status_info.system_mem.total.float
            let usage_prop = current_usage / total_mem
            let free_prop = app.status_info.free_mem.float / total_mem
            let sys_prop = (app.status_info.system_mem.used.float) / total_mem
            igText("Memory (Res)")
            same_line()
            let size = vec2(150, 20)
            let start = igGetCursorScreenPos()
            igDummy(size)
            let drawlist = igGetWindowDrawList()
            let style = igGetStyle()
            let rounding = 1.0
            let rect_min = igGetItemRectMin()
            let rect_max = igGetItemRectMax()
            let bg_color = igGetStyleColorVec4(ImGui_Col_FrameBg.ImGuiCol)[]
            let usage_color = igGetStyleColorVec4(ImGui_Col_ButtonHovered.ImGuiCol)[]
            let free_color = igGetStyleColorVec4(ImGui_Col_FrameBgActive.ImGuiCol)[]
            let sys_color = igGetStyleColorVec4(ImGui_Col_FrameBgHovered.ImGuiCol)[]
            let sys_val = sys_prop - free_prop - usage_prop
            drawlist.ImDrawList_AddRectFilled(rect_min, rect_max, to_color(bg_color), rounding, ImDrawFlags_None.ImDrawFlags)
            drawlist.ImDrawList_AddRectFilled(rect_min, rect_max - vec2(size.x * (1 - (free_prop + usage_prop)), 0), to_color(free_color), rounding, ImDrawFlags_RoundCornersAll.ImDrawFlags)
            drawlist.ImDrawList_AddRectFilled(rect_min, rect_max - vec2(size.x * (1 - usage_prop), 0), to_color(usage_color), rounding, ImDrawFlags_RoundCornersAll.ImDrawFlags)
            drawlist.ImDrawList_AddRectFilled(rect_min + vec2(size.x * (1 - (sys_val)), 0), rect_max, to_color(sys_color), rounding, ImDrawFlags_RoundCornersAll.ImDrawFlags)
            igSetCursorScreenPos(start)
            igText(fmt"{(usage_prop * 100).int}%% ({(free_prop * 100).int}%%)".cstring)
            igSetCursorScreenPos(start)
            igTextAligned(1.0, size.x, fmt"{(sys_val * 100).int}%%".cstring)
            igSetCursorScreenPos(start)
            igDummy(size)
            same_line()
            igText("System")
        igEnd()

proc new_app(): App =
    result.new
    result.file_dialog = IGFD_Create()
    result.checker_texture = create_texture()
    set_checker_texture(result.checker_texture, 0.4, 0.6)
    result.checker_sampler = create_checker_sampler()
    result.canvas_sampler = create_canvas_sampler()
    result.new_canvas_dialog.name = newStringOfCap(256)
    copy_into_str(result.new_canvas_dialog.name, result.get_new_canvas_name())
    result.new_canvas_dialog.size = VectorI(x:2000, y:2000)
    result.new_canvas_dialog.background_color = [1.0, 1.0, 1.0]
    result.new_canvas_dialog.background_transparent = false

proc main(): void =
    # Initialize SDL
    var logger = newConsoleLogger()
    check_sdl(SDL_Init(SDL_INIT_VIDEO))
    defer: SDL_Quit_proc()
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1)
    var window = SDL_CreateWindow("crowpainter", 800, 600, SDL_WINDOW_RESIZABLE or SDL_WINDOW_OPENGL)
    check_sdl(window != nil)
    defer: SDL_DestroyWindow(window)
    var gl_context = SDL_GL_CreateContext(window)
    check_sdl(gl_context != nil)
    loadExtensions()
    defer: SDL_GL_DestroyContext(gl_context)
    check_sdl(SDL_GL_MakeCurrent(window, gl_context))
    SDL_GL_SetSwapInterval(1)
    SDL_ShowWindow(window)

    # Initialize Imgui
    let ctx = igCreateContext(nil)
    defer: igDestroyContext(ctx)
    let io = igGetIO_ContextPtr(ctx)
    io.ConfigFlags = io.ConfigFlags or ImGui_ConfigFlags_DockingEnable.ImGuiConfigFlags
    io.ConfigWindowsMoveFromTitleBarOnly = true

    # Main font
    block:
        var font_cfg = ImFontConfig_ImFontConfig()
        defer: ImFontConfig_destroy(font_cfg)
        font_cfg[].FontDataOwnedByAtlas = false
        var data_temp = font_file
        io.Fonts.ImFontAtlas_AddFontFromMemoryTTF(data_temp[0].addr, font_file.len().cint, 18, font_cfg, nil)

    # Icon font
    block:
        var font_cfg = ImFontConfig_ImFontConfig()
        defer: ImFontConfig_destroy(font_cfg)
        with font_cfg[]:
            FontDataOwnedByAtlas = false
            MergeMode = true
            GlyphMinAdvanceX = 13.0
        var data_temp = icon_file
        var glyphs_range:array[2, ImWchar] = [MIN_ICON.ImWchar, MAX_ICON.ImWchar]
        io.Fonts.ImFontAtlas_AddFontFromMemoryTTF(data_temp[0].addr, font_file.len().cint, 18, font_cfg, glyphs_range[0].addr)

    ImGui_ImplSDL3_InitForOpenGL(window, gl_context)
    defer: ImGui_ImplSdl3_Shutdown()
    ImGui_ImplOpenGL3_Init("#version 430 core")
    defer: ImGui_ImplOpenGL3_Shutdown()

    # Init state
    var pool = new_thread_pool(2)
    var app = new_app()

    var style = igGetStyle()
    with style[]:
        WindowPadding = vec2(3, 3)
        FramePadding = vec2(3, 3)
        ItemSpacing = vec2(6, 3)
        ItemInnerSpacing = vec2(4, 4)
        WindowRounding = 4
        ChildRounding = 4
        FrameRounding = 4
        PopupRounding = 4
        GrabRounding = 4
        MenuItemRounding = 4
        DragDropTargetRounding = 4

    # TESTING
    block:
        app.new_project(app.new_canvas_dialog.name, app.new_canvas_dialog.size)
        app.new_layer()
        app.new_layer()
        app.new_layer()
        app.new_group()
        app.new_layer()
        app.new_layer()

    while app.running:
        var e: SDL_Event
        while SDL_PollEvent(addr e):
            if e.type_field.SDL_EventType == SDL_EVENT_QUIT:
                app.running = false
                break
            ImGui_ImplSDL3_ProcessEvent(addr e)
            # if io.WantCaptureKeyboard or io.WantCaptureMouse:
            let etype = e.type_field.SDL_EventType
            case etype:
                of SDL_EVENT_PEN_MOTION:
                    logger.log(lvlInfo, &"Pen Motion: {e.pmotion}")
                of SDL_EVENT_PEN_AXIS:
                    logger.log(lvlInfo, &"Pen Axis: {e.paxis}")
                of SDL_EVENT_PEN_DOWN:
                    logger.log(lvlInfo, &"Pen Down: {e.ptouch}")
                of SDL_EVENT_PEN_UP:
                    logger.log(lvlInfo, &"Pen Up: {e.ptouch}")
                else:
                    discard

        ImGui_Impl_OpenGL3_NewFrame()
        ImGui_ImplSDL3_NewFrame()
        igNewFrame()

        igDockSpaceOverViewport(igGetID_Str("Main Dockspace"), igGetMainViewport(), (ImGui_DockNodeFlags_PassthruCentralNode).ImGuiDockNodeFlags, ImGuiWindowClass_ImGuiWindowClass())

        app.draw_menu_bar()
        app.draw_viewports()
        app.draw_layers_list()
        app.draw_new_canvas_dialog()
        app.draw_rename_layer_dialog()
        app.draw_open_dialog()
        app.draw_save_dialog()
        app.draw_status()

        if igIsMouseReleased_Nil(ImGui_MouseButton_Left.ImGuiMouseButton):
            app.drag_layer = None()
            igClearDragDrop()

        igRender()
        glViewport(0, 0, io.DisplaySize.x.GLsizei, io.DisplaySize.y.GLsizei)
        let bg_color = style[].Colors[ImGui_Col_WindowBg.int]
        glClearColor(bg_color.x, bg_color.y, bg_color.z, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)
        ImGui_ImplOpenGL3_RenderDrawData(igGetDrawData())
        SDL_GL_SwapWindow(window)

when isMainModule:
    main()
