// Test-only behavioral oracle for the pinned Dear ImGui v1.93.1-docking.
#include "imgui_internal.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

bool frame() {
    ImGui::NewFrame();
    const bool captured = ImGui::GetIO().WantCaptureMouse;
    ImGui::SetNextWindowPos({20, 20});
    ImGui::SetNextWindowSize({140, 120});
    ImGui::Begin("Inspector");
    ImGui::End();
    ImGui::EndFrame();
    return captured;
}

bool move(ImGuiIO& io, float x) {
    io.AddMousePosEvent(x, 40);
    return frame();
}

bool button(ImGuiIO& io, ImGuiMouseButton id, bool down) {
    io.AddMouseButtonEvent(id, down);
    return frame();
}

void expect_prefix(ImGuiContext& context, bool editing_text, int count) {
    context.WantTextInputNextFrame = editing_text ? 1 : 0;
    context.InputEventsTrail.clear();
    ImGui::UpdateInputEvents(true);
    assert(context.InputEventsTrail.Size == count);
}

void check_queued_input() {
    ImGuiContext& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.AddMousePosEvent(30, 40);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
    io.AddMousePosEvent(90, 40);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
    io.AddMouseWheelEvent(0, 1);
    io.AddMouseWheelEvent(0, 1);
    expect_prefix(context, false, 3);
    assert(io.MousePos.x == 30 && io.MouseDown[0] && io.MouseDown[1]);
    expect_prefix(context, false, 3);
    assert(io.MousePos.x == 90 && !io.MouseDown[0] && !io.MouseDown[1]);
    expect_prefix(context, false, 2);
    assert(io.MouseWheel == 2);

    io.AddKeyEvent(ImGuiKey_G, true);
    io.AddInputCharacter('g');
    io.AddKeyEvent(ImGuiKey_LeftArrow, true);
    io.AddInputCharacter('x');
    io.AddKeyEvent(ImGuiKey_G, false);
    io.AddKeyEvent(ImGuiKey_LeftArrow, false);
    expect_prefix(context, true, 2);
    assert(io.InputQueueCharacters.Size == 1 && io.InputQueueCharacters[0] == 'g');
    expect_prefix(context, true, 1);
    expect_prefix(context, true, 2);
    assert(io.InputQueueCharacters.Size == 2 && io.InputQueueCharacters[1] == 'x');
    expect_prefix(context, true, 1);
    assert(context.InputEventsQueue.empty());
    ImGui::DestroyContext();
}

void check_button_frame() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    auto& style = ImGui::GetStyle();
    style.FrameRounding = 0.0f;
    style.FrameBorderSize = 0.0f;
    constexpr ImU32 colors[] = {0xff604020, 0xff674828, 0xff806040};
    for (int i = 0; i != 3; ++i)
        style.Colors[ImGuiCol_Button + i] = ImGui::ColorConvertU32ToFloat4(colors[i]);

    auto frame = [&](bool expected, int color_index) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({20, 20});
        ImGui::SetNextWindowSize({140, 120});
        ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
        assert(ImGui::GetID("é") == 0x2fa2e4cb);
        ImGui::PushID("Display");
        assert(ImGui::GetID("Mode###mode") == 0xd0618584);
        assert(ImGui::GetID("Different###mode") == ImGui::GetID("mode"));
        assert(ImGui::GetID("Mode##other") == 0xdd8a20f1);
        assert(*ImGui::FindRenderedTextEnd("Mode###mode") == '#');
        ImGui::SetCursorScreenPos({32, 42});
        auto& draw = *ImGui::GetWindowDrawList();
        const int base = draw.VtxBuffer.Size;
        const int first = draw.IdxBuffer.Size;
        assert(ImGui::Button("###mode", {56, 20}) == expected);
        if (color_index >= 0) {
            assert(draw.VtxBuffer.Size == base + 4 && draw.IdxBuffer.Size == first + 6);
            const int indices[] = {0, 1, 2, 0, 2, 3};
            for (int i = 0; i != 6; ++i)
                assert(draw.IdxBuffer[first + i] == base + indices[i]);
            assert(draw.VtxBuffer[base].col == colors[color_index]);
            assert(draw.VtxBuffer[base + 1].pos.x == 88 && draw.VtxBuffer[base + 1].pos.y == 42);
            assert(draw.VtxBuffer[base].uv.x == io.Fonts->TexUvWhitePixel.x);
        }
        // The large mesh rollover originates in ImDrawList::PrimReserve.
        ImDrawList large(&context.DrawListSharedData);
        large._ResetForNewFrame();
        large.Flags |= ImDrawListFlags_AllowVtxOffset;
        large.PushTexture(2);
        for (int i = 0; i != 16384; ++i)
            large.AddImage(2, {32, 42}, {88, 62});
        assert(large.CmdBuffer.Size == 2);
        assert(large.CmdBuffer[1].VtxOffset == 65532);
        assert(large.CmdBuffer[1].IdxOffset == 98298);
        assert(large.CmdBuffer[1].ElemCount == 6);
        assert(large.VtxBuffer[1].uv.x == 1 && large.VtxBuffer[1].uv.y == 0);

        ImGui::PopID();
        ImGui::End();
        ImGui::EndFrame();
    };

    frame(false, 0);
    frame(false, 0);
    io.AddMousePosEvent(40, 49);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    frame(false, 2);
    frame(true, 1);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    frame(false, 2);
    io.AddMousePosEvent(99, 49);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    frame(false, 0);
    ImGui::DestroyContext();
}

void check_label_geometry() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    ImFontConfig config;
    config.SizePixels = 12.0f;
    ImFont* font = io.Fonts->AddFontDefaultBitmap(&config);
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({320, 240});
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
    ImGui::PushFont(font, 12.0f);
    assert(context.FontSize == 12.0f);
    auto* baked = font->GetFontBaked(12.0f);
    assert(baked->Size == 12.0f);

    auto metric = [&](ImWchar cp, float advance, ImVec2 min, ImVec2 max, float u0, float u1) -> ImFontGlyph* {
        auto* glyph = baked->FindGlyph(cp);
        glyph->AdvanceX = advance;
        glyph->X0 = min.x;
        glyph->Y0 = min.y;
        glyph->X1 = max.x;
        glyph->Y1 = max.y;
        glyph->U0 = u0;
        glyph->U1 = u1;
        glyph->V0 = 0.125f;
        glyph->V1 = 0.375f;
        glyph->Visible = 1;
        glyph->Colored = 0;
        baked->IndexAdvanceX[cp] = advance;
        return glyph;
    };
    metric('A', 8, {0, 2}, {8, 10}, 0, 0.25f);
    metric(0xe9, 6, {0, 1}, {6, 9}, 0.25f, 0.625f);
    metric('B', 6, {0, 2}, {6, 10}, 0.375f, 0.625f);
    metric('C', 7, {0, 2}, {7, 10}, 0.625f, 0.875f);
    metric('.', 3, {0, 7}, {3, 10}, 0.875f, 1.0f);
    metric(' ', 4, {0, 0}, {0, 0}, 0, 0)->Visible = 0;
    auto measure = ImGui::CalcTextSize("Aé\n");
    assert(measure.x == 14 && measure.y == 12);

    auto* draw = ImGui::GetWindowDrawList();
    const int base = draw->VtxBuffer.Size;
    ImGui::RenderTextClipped({34, 44}, {47, 60}, "Aé###mode", nullptr, nullptr, {0, 0.5f});
    assert(draw->VtxBuffer.Size == base + 8);
    assert(draw->VtxBuffer[base].pos.x == 34 && draw->VtxBuffer[base].pos.y == 48);
    assert(draw->VtxBuffer[base + 5].pos.x == 47 && draw->VtxBuffer[base + 5].pos.y == 47);
    assert(draw->VtxBuffer[base + 5].uv.x == 0.5625f && draw->VtxBuffer[base + 5].uv.y == 0.125f);
    assert(draw->VtxBuffer[base + 6].uv.y == 0.375f);

    const char* wrapped = "AA BB CC";
    auto wrapped_size = ImGui::CalcTextSize(wrapped, nullptr, false, 20.0f);
    assert(wrapped_size.x == 16 && wrapped_size.y == 36);
    assert(font->CalcWordWrapPosition(12.0f, wrapped, wrapped + strlen(wrapped), 20.0f) - wrapped == 2);
    const char* blanks = "AA   BB";
    auto blanks_size = ImGui::CalcTextSize(blanks, nullptr, false, 16.0f);
    assert(blanks_size.x == 16 && blanks_size.y == 24);
    assert(font->CalcWordWrapPosition(12.0f, blanks, blanks + strlen(blanks), 16.0f) - blanks == 2);
    const char* punctuation = "AA.BB";
    auto punctuation_size = ImGui::CalcTextSize(punctuation, nullptr, false, 20.0f);
    assert(punctuation_size.x == 19 && punctuation_size.y == 24);
    assert(font->CalcWordWrapPosition(12.0f, punctuation, punctuation + strlen(punctuation), 20.0f) - punctuation == 3);
    const char* narrow = "AAAA";
    auto narrow_size = ImGui::CalcTextSize(narrow, nullptr, false, 10.0f);
    assert(narrow_size.x == 8 && narrow_size.y == 48);
    assert(font->CalcWordWrapPosition(12.0f, narrow, narrow + strlen(narrow), 10.0f) - narrow == 1);

    const int wrapped_base = draw->VtxBuffer.Size;
    ImGui::RenderTextWrapped({10, 20}, wrapped, nullptr, 20.0f);
    assert(draw->VtxBuffer.Size == wrapped_base + 24);
    assert(draw->VtxBuffer[wrapped_base].pos.x == 10 && draw->VtxBuffer[wrapped_base].pos.y == 22);
    assert(draw->VtxBuffer[wrapped_base + 8].pos.x == 10 && draw->VtxBuffer[wrapped_base + 8].pos.y == 34);
    assert(draw->VtxBuffer[wrapped_base + 16].pos.x == 10 && draw->VtxBuffer[wrapped_base + 16].pos.y == 46);

    metric(0xe9, 8, {0, 1}, {7, 11}, 0.1f, 0.3f);
    metric('#', 8, {0, 1}, {7, 11}, 0.1f, 0.3f);
    const char* literal = "é##é";
    const auto literal_size = ImGui::CalcTextSize(literal, nullptr, false, 3.0f);
    assert(literal_size.x == 8 && literal_size.y == 48);
    const int literal_base = draw->VtxBuffer.Size;
    ImGui::RenderTextWrapped({10, 70}, literal, nullptr, 3.0f);
    assert(draw->VtxBuffer.Size == literal_base + 16);


    ImGui::PopFont();
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext();
}

void check_child_scroll() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;
    io.AddMousePosEvent(25, 20);

    auto frame = [&](float scroll_max, float scroll, float cursor_y) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({50, 40});
        ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
        ImGuiWindow* window = ImGui::GetCurrentWindow();
        assert(window->ScrollMax.y == scroll_max);
        assert(window->Scroll.y == scroll);
        assert(window->DC.CursorPos.y == cursor_y);
        ImGui::ItemSize({20, 100});
        ImGui::End();
        ImGui::EndFrame();
    };

    frame(0.0f, 0.0f, 0.0f);
    frame(60.0f, 0.0f, 0.0f);
    io.AddMouseWheelEvent(0.0f, -1.0f);
    frame(60.0f, 26.0f, -26.0f);
    io.AddMouseWheelEvent(0.0f, -1.0f);
    frame(60.0f, 52.0f, -52.0f);
    io.AddMouseWheelEvent(0.0f, 2.0f);
    frame(60.0f, 0.0f, 0.0f);
    ImGui::DestroyContext();
}

void check_item_layout() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;
    style.ChildBorderSize = 0.0f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({10, 20});
    ImGui::SetNextWindowSize({320, 240});
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    ImGui::SetCursorScreenPos({10, 20});
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 20);
    ImGui::ItemSize({50, 20});
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 44);
    ImGui::SameLine(0, -1);
    assert(ImGui::GetCursorScreenPos().x == 68 && ImGui::GetCursorScreenPos().y == 20);
    ImGui::ItemSize({20, 10});
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 44);
    ImGui::SameLine(30, 2);
    assert(ImGui::GetCursorScreenPos().x == 42 && ImGui::GetCursorScreenPos().y == 20);
    ImGui::ItemSize({10, 10});
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 44);
    ImGui::Indent(12);
    assert(ImGui::GetCursorScreenPos().x == 22 && ImGui::GetCursorScreenPos().y == 44);
    ImGui::ItemSize({8, 6});
    assert(ImGui::GetCursorScreenPos().x == 22 && ImGui::GetCursorScreenPos().y == 54);
    ImGui::Unindent(12);
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 54);
    assert(window->DC.CursorMaxPos.x == 88 && window->DC.CursorMaxPos.y == 50);

    ImGui::SetCursorScreenPos({50, -10});
    assert(ImGui::BeginChild("Region", {70, 60}));
    ImGuiWindow* child = ImGui::GetCurrentWindow();
    assert(child->ParentWindow == window);
    assert(child->Pos.x == 50 && child->Pos.y == -10);
    assert(child->DC.CursorPos.x == 50 && child->DC.CursorPos.y == -10);
    assert(child->ClipRect.Min.x >= 50 && child->ClipRect.Min.x <= 51);
    assert(child->ClipRect.Min.y == 20);
    assert(child->ClipRect.Max.x == 120 && child->ClipRect.Max.y == 50);
    ImGui::ItemSize({4, 4});
    assert(ImGui::GetCursorScreenPos().x == 50 && ImGui::GetCursorScreenPos().y == -2);
    ImGui::EndChild();
    assert(ImGui::GetCursorScreenPos().x == 10 && ImGui::GetCursorScreenPos().y == 54);
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext();
}

void check_layout_state() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;
    style.ChildBorderSize = 0.0f;
    style.ItemSpacing = {8, 4};
    style.FramePadding = {4, 3};
    style.ItemInnerSpacing = {4, 4};
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({200, 100});
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoTitleBar);
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    const float font = context.FontSize;
    assert(window->DC.ItemWidthDefault == ImTrunc(200.0f * 0.65f));

    ImGui::SetCursorPos({10, 20});
    assert(ImGui::GetCursorPosX() == 10 && ImGui::GetCursorPosY() == 20);
    ImGui::SetCursorPosX(14);
    ImGui::SetCursorPosY(24);
    assert(ImGui::GetCursorPosX() == 14 && ImGui::GetCursorPosY() == 24);

    ImGui::SetCursorPos({0, 0});
    ImGui::NewLine();
    assert(ImGui::GetCursorPosY() == ImTrunc(font + style.ItemSpacing.y));
    ImGui::SetCursorPos({0, 0});
    ImGui::AlignTextToFramePadding();
    ImGui::NewLine();
    assert(ImGui::GetCursorPosY() == ImTrunc(font + style.FramePadding.y * 2.0f + style.ItemSpacing.y));
    ImGui::Spacing();
    assert(ImGui::GetCursorPosY() == ImTrunc(font + 10.0f + style.ItemSpacing.y));
    ImGui::Dummy({5, 7});
    assert(ImGui::GetCursorPosY() == ImTrunc(font + 14.0f + 7.0f + style.ItemSpacing.y));
    const ImVec2 avail_top = ImGui::GetContentRegionAvail();
    assert(avail_top.x == 200.0f && avail_top.y == 100.0f - font - 25.0f);

    assert(ImGui::CalcItemWidth() == ImTrunc(200.0f * 0.65f));
    ImGui::PushItemWidth(50.0f);
    assert(ImGui::CalcItemWidth() == 50.0f);
    ImGui::SetNextItemWidth(80.0f);
    assert(ImGui::CalcItemWidth() == 80.0f);
    ImGui::ItemAdd({{0, 0}, {0, 0}}, 0);
    assert(ImGui::CalcItemWidth() == 50.0f);
    ImGui::SetNextItemWidth(-20.0f);
    assert(ImGui::CalcItemWidth() == ImTrunc(200.0f - 20.0f));
    ImGui::ItemAdd({{0, 0}, {0, 0}}, 0);

    ImGui::PushMultiItemsWidths(3, 100.0f);
    assert(ImGui::CalcItemWidth() == 30.0f);
    ImGui::PopItemWidth();
    assert(ImGui::CalcItemWidth() == 31.0f);
    ImGui::PopItemWidth();
    assert(ImGui::CalcItemWidth() == 31.0f);
    ImGui::PopItemWidth();
    assert(ImGui::CalcItemWidth() == 50.0f);
    ImGui::PopItemWidth();
    assert(ImGui::CalcItemWidth() == ImTrunc(200.0f * 0.65f));

    ImVec2 sized = ImGui::CalcItemSize({0.0f, -10.0f}, 50.0f, 60.0f);
    assert(sized.x == 50.0f);
    assert(sized.y == ImMax(4.0f, ImGui::GetContentRegionAvail().y - 10.0f));

    ImGui::SetCursorPos({0, 60});
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    assert(ImGui::BeginChild("Fill", {0, 0}));
    assert(ImGui::GetWindowSize().x == avail.x && ImGui::GetWindowSize().y == avail.y);
    ImGui::EndChild();
    ImGui::SetCursorPos({0, 60});
    assert(ImGui::BeginChild("Inset", {-10.0f, -20.0f}));
    assert(ImGui::GetWindowSize().x == avail.x - 10.0f && ImGui::GetWindowSize().y == avail.y - 20.0f);
    ImGui::EndChild();

    ImGui::SetCursorPos({0, 90});
    window->DC.LayoutType = ImGuiLayoutType_Horizontal;
    ImGui::ItemSize({10, 5});
    assert(ImGui::GetCursorScreenPos().x == 18 && ImGui::GetCursorScreenPos().y == 90);
    ImGui::ItemSize({20, 3});
    assert(ImGui::GetCursorScreenPos().x == 46 && ImGui::GetCursorScreenPos().y == 90);
    ImGui::NewLine();
    assert(ImGui::GetCursorScreenPos().x == 0 && ImGui::GetCursorScreenPos().y == 99);
    window->DC.LayoutType = ImGuiLayoutType_Vertical;
    ImGui::End();
    ImGui::EndFrame();
    ImGui::DestroyContext();
}

void check_popup_cancel() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {400, 300};
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImVec2 button_center;
    int step = 0;
    const auto submit = [&](bool open, int popup_count, bool active) {
        ++step;
        ImGui::NewFrame();
        ImGui::Begin("Panel");
        if (open) {
            ImGui::SetNextWindowPos({40, 50});
            ImGui::OpenPopup("Parent");
        }
        if (ImGui::BeginPopup("Parent")) {
            if (open) {
                ImGui::SetNextWindowPos({110, 130});
                ImGui::OpenPopup("Child");
            }
            if (ImGui::BeginPopup("Child")) {
                assert(!ImGui::Button("Button"));
                assert(ImGui::IsItemActive() == active);
                button_center = context.LastItemData.Rect.GetCenter();
                ImGui::EndPopup();
            }
            ImGui::EndPopup();
        }
        ImGui::End();
        if (context.OpenPopupStack.Size != popup_count)
            std::fprintf(stderr, "popup cancel step %d: expected %d levels, got %d\n",
                         step, popup_count, context.OpenPopupStack.Size);
        assert(context.OpenPopupStack.Size == popup_count);
        ImGui::EndFrame();
    };
    submit(true, 2, false);
    submit(false, 2, false);
    io.AddMousePosEvent(button_center.x, button_center.y);
    submit(false, 2, false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    submit(false, 2, true);
    io.AddKeyEvent(ImGuiKey_Escape, true);
    submit(false, 2, false);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiKey_Escape, false);
    submit(false, 2, false);
    submit(false, 2, false);
    io.AddKeyEvent(ImGuiKey_Escape, true);
    submit(false, 1, false);
    io.AddKeyEvent(ImGuiKey_Escape, false);
    submit(false, 1, false);
    io.AddKeyEvent(ImGuiKey_Escape, true);
    submit(false, 0, false);
    ImGui::DestroyContext();
}

void check_nav() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;

    // Five stacked 40x10 buttons plus one right-column item in a 200x40
    // window, so items d/e live past the clip and nav must scroll.
    ImGuiID ids[5] = {};
    bool pressed[5] = {};
    const char* labels[] = {"a", "b", "c", "d", "e"};
    const ImVec2 pos[] = {{0, 0}, {0, 14}, {60, 14}, {0, 42}, {0, 60}};
    float scroll_y = 0;
    int focus_here = -1; // item index to SetKeyboardFocusHere() after, or -1
    const auto submit = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({200, 40});
        ImGui::Begin("Panel", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize);
        scroll_y = ImGui::GetCurrentWindow()->Scroll.y;
        for (int n = 0; n < 5; n++) {
            ImGui::SetCursorScreenPos(pos[n]);
            ids[n] = ImGui::GetID(labels[n]);
            pressed[n] = ImGui::Button(labels[n], {40, 10});
            if (n == focus_here)
                ImGui::SetKeyboardFocusHere();
        }
        focus_here = -1;
        ImGui::End();
        ImGui::EndFrame();
    };
    const auto tap = [&](ImGuiKey key) {
        io.AddKeyEvent(key, true);
        submit();
        io.AddKeyEvent(key, false);
        submit();
    };
    const auto tap_shift = [&](ImGuiKey key) {
        io.AddKeyEvent(ImGuiMod_Shift, true);
        io.AddKeyEvent(key, true);
        submit();
        io.AddKeyEvent(key, false);
        io.AddKeyEvent(ImGuiMod_Shift, false);
        submit();
    };

    submit();
    assert(context.NavId == 0 && context.NavWindow != nullptr);

    // Begin seeded an init request; it applies at the next NewFrame, so the
    // Down press leaves "a" focused AND queues a scored move.
    io.AddKeyEvent(ImGuiKey_DownArrow, true);
    submit();
    assert(context.NavId == ids[0]);
    // Release frame: the queued move resolves. b sits directly below a.
    io.AddKeyEvent(ImGuiKey_DownArrow, false);
    submit();
    assert(context.NavId == ids[1]);
    assert(context.NavCursorVisible);
    // Right from b crosses the row gap to c.
    tap(ImGuiKey_RightArrow);
    assert(context.NavId == ids[2]);
    // Down twice walks to the clipped items; e requires scrolling.
    tap(ImGuiKey_DownArrow);
    assert(context.NavId == ids[3]);
    tap(ImGuiKey_DownArrow);
    assert(context.NavId == ids[4]);
    // The scroll target was written when e won; the next Begin applies it.
    submit();
    assert(scroll_y > 0);

    // Tab wraps to the first item; Shift+Tab wraps back to the last.
    tap(ImGuiKey_Tab);
    assert(context.NavId == ids[0]);
    tap_shift(ImGuiKey_Tab);
    assert(context.NavId == ids[4]);

    // Space activates the focused item on the press edge.
    io.AddKeyEvent(ImGuiKey_Space, true);
    submit();
    assert(pressed[4]);
    io.AddKeyEvent(ImGuiKey_Space, false);
    submit();
    assert(!pressed[4]);

    // PageDown moves focus toward the bottom and scrolls it into view.
    io.AddKeyEvent(ImGuiKey_Tab, true); submit(); // back to a
    io.AddKeyEvent(ImGuiKey_Tab, false); submit();
    assert(context.NavId == ids[0]);
    // The visible set is preferred over a clipped item: b is the
    // bottom-most still-visible candidate, so focus stays on it.
    tap(ImGuiKey_PageDown);
    assert(context.NavId == ids[1]);
    // A second PageDown has no visible candidate below the offset rect,
    // so the clipped item d wins the regular score.
    tap(ImGuiKey_PageDown);
    assert(context.NavId == ids[3]);
    submit();
    assert(scroll_y > 0);

    // End lands on the bottom-most item and scrolls to the content edge.
    tap(ImGuiKey_End);
    assert(context.NavId == ids[4]);
    submit();
    submit();
    assert(scroll_y > 0);

    // Home lands on the top item and scrolls back to the top edge.
    tap(ImGuiKey_Home);
    assert(context.NavId == ids[0]);
    submit();
    submit();
    assert(scroll_y == 0.0f);

    // Escape with no active item clears nav focus.
    tap(ImGuiKey_Escape);
    assert(context.NavId == 0);

    // SetKeyboardFocusHere queues a focus move that lands on the first
    // can_stop item after the call site and activates it.
    focus_here = 2; // after button c
    submit();
    submit();
    assert(context.NavId == ids[3]);
    assert(context.NavCursorVisible);

    ImGui::DestroyContext();
}

void check_button_behavior() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.DeltaTime = 1.0f / 60.0f;
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;

    const ImRect bb(10, 10, 50, 30);
    bool hovered = false;
    bool held = false;
    bool pressed = false;
    ImGuiID id = 0;
    ImGuiButtonFlags flags = 0;
    bool repeat = false;
    bool submit_second = false;
    bool hovered_second = false;
    ImGuiButtonFlags second_flags = 0;
    const auto submit = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({200, 40});
        ImGui::Begin("Panel", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize);
        if (repeat)
            ImGui::PushItemFlag(ImGuiItemFlags_ButtonRepeat, true);
        ImGui::ItemSize(bb);
        ImGui::ItemAdd(bb, id = ImGui::GetID("x"));
        pressed = ImGui::ButtonBehavior(bb, id, &hovered, &held, flags);
        if (repeat)
            ImGui::PopItemFlag();
        if (submit_second) {
            const ImGuiID second_id = ImGui::GetID("second");
            ImGui::ItemAdd(bb, second_id);
            ImGui::ButtonBehavior(bb, second_id, &hovered_second, nullptr, second_flags);
        }
        ImGui::End();
        ImGui::EndFrame();
    };

    // Navigation activation first: the seeded init request focuses the
    // item, an arrow key reveals the cursor, and Space presses on the
    // activate edge then holds while down.
    submit();
    submit();
    assert(context.NavId == id);
    io.AddKeyEvent(ImGuiKey_RightArrow, true);
    submit();
    io.AddKeyEvent(ImGuiKey_RightArrow, false);
    submit();
    assert(context.NavCursorVisible);
    io.AddKeyEvent(ImGuiKey_Space, true);
    submit();
    assert(pressed && context.ActiveId == id);
    assert(context.ActiveIdSource == ImGuiInputSource_Keyboard);
    submit();
    assert(!pressed && held);
    io.AddKeyEvent(ImGuiKey_Space, false);
    submit();
    assert(!pressed && !held && context.ActiveId == 0);

    // Default press policy: no press on the down edge, held while down.
    io.AddMousePosEvent(30, 20);
    submit();
    assert(hovered && !held && !pressed);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    submit();
    assert(!pressed && held);
    assert(context.ActiveId == id && context.ActiveIdMouseButton == 0);
    assert(context.ActiveIdSource == ImGuiInputSource_Mouse);
    // Dragging outside keeps the hold; releasing outside reports nothing.
    io.AddMousePosEvent(150, 20);
    submit();
    assert(held && !pressed);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    submit();
    assert(!pressed && !held && context.ActiveId == 0);
    // Releasing back inside reports the press and clears the active id.
    io.AddMousePosEvent(30, 20);
    submit();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    submit();
    assert(held && !pressed);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    submit();
    assert(pressed && !held && context.ActiveId == 0);

    // PressedOnClick reports on the down edge.
    flags = ImGuiButtonFlags_PressedOnClick;
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    submit();
    assert(pressed && held);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    submit();
    flags = 0;

    // ButtonRepeat: the press policy defaults to click and typematic
    // repeats while held (KeyRepeatDelay 0.275s, KeyRepeatRate 0.05s at
    // 60 fps).
    repeat = true;
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    int presses = 0;
    for (int frame_no = 0; frame_no < 30; frame_no++) {
        submit();
        presses += pressed;
    }
    assert(presses == 6);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    repeat = false;
    submit();

    // Overlap is permitted by the current hover owner. An overlapping
    // item needs ownership in the previous frame before reporting hover.
    flags = ImGuiButtonFlags_AllowOverlap;
    io.AddMousePosEvent(150, 20);
    submit();
    io.AddMousePosEvent(30, 20);
    submit();
    assert(!hovered);
    submit();
    assert(hovered);
    submit_second = true;
    submit();
    assert(hovered && hovered_second);
    submit();
    assert(!hovered && hovered_second);
    flags = 0;
    second_flags = ImGuiButtonFlags_AllowOverlap;
    submit();
    assert(hovered && !hovered_second);

    ImGui::DestroyContext();
}

void check_scrollbar() {
    auto& context = *ImGui::CreateContext();
    auto& io = context.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.Fonts->GetTexDataAsRGBA32(nullptr, nullptr, nullptr);
    auto& style = ImGui::GetStyle();
    style.WindowPadding = {0, 0};
    style.WindowBorderSize = 0.0f;
    style.WindowRounding = 0.0f;
    style.ScrollbarSize = 10.0f;
    style.ScrollbarPadding = 2.0f;
    style.ScrollbarRounding = 0.0f;
    style.GrabMinSize = 12.0f;
    io.ConfigScrollbarScrollByPage = false; // donor default is true
    ImS64 scroll = 0;
    const auto bar = [&](ImGuiID id, const ImRect& bb_frame) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({100, 50});
        ImGui::Begin("Panel", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize);
        ImGui::GetCurrentWindow()->ScrollbarSizes.x = 10.0f;
        ImGui::ScrollbarEx(bb_frame, id, ImGuiAxis_Y, &scroll, 50, 150, 0);
        ImGui::End();
        ImGui::EndFrame();
    };

    // Idle geometry: track {92,2,98,48}, grab = trunc(46*50/150) = 15 px.
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({100, 50});
    ImGui::Begin("Panel", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize);
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    window->ScrollbarSizes.x = 10.0f;
    const ImGuiID bar_id = ImGui::GetWindowScrollbarID(window, ImGuiAxis_Y);
    const ImRect bb_frame = ImGui::GetWindowScrollbarRect(window, ImGuiAxis_Y);
    assert(bb_frame.Min.x == 90 && bb_frame.Min.y == 0);
    assert(bb_frame.Max.x == 100 && bb_frame.Max.y == 50);
    ImGui::ScrollbarEx(bb_frame, bar_id, ImGuiAxis_Y, &scroll, 50, 150, 0);
    assert(scroll == 0);
    // Window background quad first, then track and grab quads.
    assert(window->DrawList->VtxBuffer.Size >= 12);
    assert(window->DrawList->VtxBuffer[4].pos.x == 90 && window->DrawList->VtxBuffer[4].pos.y == 0);
    assert(window->DrawList->VtxBuffer[8].pos.x == 92 && window->DrawList->VtxBuffer[8].pos.y == 2);
    ImGui::End();
    ImGui::EndFrame();

    // Press on the grab: click-delta preserved, scroll unchanged.
    io.AddMousePosEvent(95, 10);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    bar(bar_id, bb_frame);
    assert(scroll == 0);
    // Drag 10 px through 31 px of grab travel: trunc(10*100/31) = 32.
    io.AddMousePosEvent(95, 20);
    bar(bar_id, bb_frame);
    assert(scroll == 32);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    bar(bar_id, bb_frame);
    assert(scroll == 32);
    // Track click below the grab centers it on the cursor: trunc(98.4) = 98.
    io.AddMousePosEvent(95, 40);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    bar(bar_id, bb_frame);
    assert(scroll == 98);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    bar(bar_id, bb_frame);
    assert(scroll == 98);

    // Page mode: a track press pages one visible extent, then repeats.
    io.ConfigScrollbarScrollByPage = true;
    io.AddMousePosEvent(95, 10);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    bar(bar_id, bb_frame);
    assert(scroll == 48);
    for (int n = 0; n < 25; n++)
        bar(bar_id, bb_frame);
    assert(scroll == 0);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    bar(bar_id, bb_frame);
    io.ConfigScrollbarScrollByPage = false;

    // A track shorter than wide fades out and stops interacting.
    scroll = 0;
    io.AddMousePosEvent(20, 5);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    bar(bar_id, {{0, 0}, {40, 10}});
    assert(scroll == 0);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    bar(bar_id, bb_frame);
    ImGui::DestroyContext();
}

void check_texture_requests() {
    ImTextureData tex;
    tex.UniqueID = 0;
    assert(tex.Status == ImTextureStatus_Destroyed);
    tex.Create(ImTextureFormat_RGBA32, 64, 64);
    assert(tex.Status == ImTextureStatus_WantCreate);
    assert(tex.TexID == ImTextureID_Invalid);

    ImTextureDataQueueUpload(&tex, 4, 4, 8, 8);
    assert(tex.Status == ImTextureStatus_WantCreate); // create covers queued rects
    assert(tex.UpdateRect.x == 4 && tex.UpdateRect.y == 4 && tex.UpdateRect.w == 8 && tex.UpdateRect.h == 8);
    assert(tex.UsedRect.x == 0 && tex.UsedRect.y == 0 && tex.UsedRect.w == 12 && tex.UsedRect.h == 12);
    assert(tex.Updates.Size == 0);

    tex.SetTexID((ImTextureID)7);
    tex.Updates.Size = 0;
    tex.SetStatus(ImTextureStatus_OK);
    assert(!ImTextureDataUpdateNewFrame(&tex));
    assert(tex.UpdateRect.w == 0 && tex.UpdateRect.x == (unsigned short)~0);

    ImTextureDataQueueUpload(&tex, 10, 10, 4, 4);
    ImTextureDataQueueUpload(&tex, 20, 4, 6, 8);
    assert(tex.Status == ImTextureStatus_WantUpdates);
    assert(tex.Updates.Size == 2);
    assert(tex.UpdateRect.x == 10 && tex.UpdateRect.y == 4 && tex.UpdateRect.w == 16 && tex.UpdateRect.h == 10);
    assert(tex.UsedRect.x == 0 && tex.UsedRect.y == 0 && tex.UsedRect.w == 26 && tex.UsedRect.h == 14);

    tex.Updates.Size = 0;
    tex.SetStatus(ImTextureStatus_OK);
    tex.WantDestroyNextFrame = true;
    assert(!ImTextureDataUpdateNewFrame(&tex));
    assert(tex.Status == ImTextureStatus_WantDestroy);
    assert(tex.UnusedFrames == 1);

    tex.SetTexID(ImTextureID_Invalid);
    tex.SetStatus(ImTextureStatus_Destroyed); // scheduled: stays Destroyed
    assert(tex.Status == ImTextureStatus_Destroyed);
    assert(ImTextureDataUpdateNewFrame(&tex)); // remove_from_list

    // Backend-initiated destroy with live pixels re-requests creation.
    ImTextureData tex2;
    tex2.UniqueID = 1;
    tex2.Create(ImTextureFormat_Alpha8, 16, 16);
    tex2.SetTexID((ImTextureID)3);
    tex2.SetStatus(ImTextureStatus_OK);
    tex2.SetTexID(ImTextureID_Invalid);
    tex2.SetStatus(ImTextureStatus_Destroyed);
    assert(tex2.Status == ImTextureStatus_WantCreate);
}

}

void check_single_line_edit() {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    io.ConfigMacOSXBehaviors = false;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    char value[192] = {};
    bool active = false;
    const auto submit = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({320, 240});
        ImGui::Begin("Edit", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::SetCursorScreenPos({10, 10});
        ImGui::SetNextItemWidth(180);
        ImGui::InputTextWithHint("##edit", "Filter…", value, sizeof(value));
        active = ImGui::IsItemActive();
        ImGui::End();
        ImGui::EndFrame();
    };
    const auto press = [&](ImGuiKey key) {
        io.AddKeyEvent(key, true);
        submit();
        io.AddKeyEvent(key, false);
        submit();
    };
    submit();
    submit();
    io.AddMousePosEvent(20, 20);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    io.AddInputCharactersUTF8("AéΩ");
    submit();
    assert(active && std::strcmp(value, "") == 0);
    submit();
    assert(std::strcmp(value, "AéΩ") == 0);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    submit();
    press(ImGuiKey_LeftArrow);
    press(ImGuiKey_Backspace);
    assert(std::strcmp(value, "AΩ") == 0);
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    press(ImGuiKey_Z);
    assert(std::strcmp(value, "AéΩ") == 0);
    press(ImGuiKey_Y);
    assert(std::strcmp(value, "AΩ") == 0);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    submit();
    press(ImGuiKey_Escape);
    assert(!active && std::strcmp(value, "") == 0);
    io.AddMousePosEvent(30, 20);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    submit();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    submit();
    ImGui::GetPlatformIO().Platform_GetClipboardTextFn = [](ImGuiContext*) {
        return "naïve\n#材\t";
    };
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    press(ImGuiKey_V);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    submit();
    press(ImGuiKey_Enter);
    assert(!active && std::strcmp(value, "naïve #材") == 0);
    ImGui::DestroyContext();
}

static void check_widgets_and_numeric() {
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {400, 300};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    // 1. HSV <-> RGB conversion matches Dear ImGui formulas.
    float h = 0, s = 0, v = 0, r = 0, g = 0, b = 0;
    ImGui::ColorConvertRGBtoHSV(0.2f, 0.55f, 0.85f, h, s, v);
    ImGui::ColorConvertHSVtoRGB(h, s, v, r, g, b);
    assert(std::fabs(r - 0.2f) < 1e-4f && std::fabs(g - 0.55f) < 1e-4f && std::fabs(b - 0.85f) < 1e-4f);

    // 2. DragFloat relative scrub + IsItemDeactivatedAfterEdit + Escape cancel.
    float drag_val = 1.0f;
    bool deact = false, deact_after_edit = false;
    auto run_drag = [&]() {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({400, 300});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        ImGui::Begin("Drag", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        ImGui::SetNextItemWidth(120.0f);
        ImGui::DragFloat("Exposure", &drag_val, 0.1f, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        deact = ImGui::IsItemDeactivated();
        deact_after_edit = ImGui::IsItemDeactivatedAfterEdit();
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
    };
    run_drag();
    io.AddMousePosEvent(40.0f, 10.0f);
    run_drag();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    run_drag();
    io.AddMousePosEvent(50.0f, 10.0f);
    run_drag();
    assert(drag_val > 1.5f);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    run_drag();
    assert(deact && deact_after_edit);

    // 3. BeginTable proportional stretch + fixed column sizing.
    float col0_w = 0.0f, col1_w = 0.0f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({400, 300});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::Begin("Tbl", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
    if (ImGui::BeginTable("##t", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV, {300.0f, 0.0f})) {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 60.0f);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        col0_w = ImGui::GetContentRegionAvail().x;
        ImGui::TableNextColumn();
        col1_w = ImGui::GetContentRegionAvail().x;
        ImGui::EndTable();
    }
    ImGui::End();
    ImGui::PopStyleVar();
    ImGui::Render();
    assert(col0_w > col1_w && col1_w > 40.0f && col1_w <= 60.0f);

    ImGui::DestroyContext();
}

void check_table_sort_clipper_and_drag_drop() {
    auto& ctx = *ImGui::CreateContext();
    auto& io = ctx.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {400, 300};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    // 1. TableSortSpecs: SortTristate + SortMulti cycle and dirty flag.
    auto run_sort = [&](bool clear_dirty, int* out_count, int* out_col0, ImGuiSortDirection* out_dir0, bool* out_dirty) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({320, 200});
        ImGui::Begin("SortWin", nullptr, ImGuiWindowFlags_NoDecoration);
        if (ImGui::BeginTable("##sort", 2, ImGuiTableFlags_Sortable | ImGuiTableFlags_SortTristate | ImGuiTableFlags_SortMulti)) {
            ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 1.0f, 10);
            ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 80.0f, 20);
            ImGui::TableHeadersRow();
            ImGuiTableSortSpecs* specs = ImGui::TableGetSortSpecs();
            assert(specs != nullptr);
            *out_count = specs->SpecsCount;
            *out_dirty = specs->SpecsDirty;
            if (specs->SpecsCount > 0) {
                *out_col0 = specs->Specs[0].ColumnIndex;
                *out_dir0 = specs->Specs[0].SortDirection;
            }
            if (clear_dirty)
                specs->SpecsDirty = false;
            ImGui::EndTable();
        }
        ImGui::End();
        ImGui::Render();
    };
    int scount = -1, scol0 = -1;
    ImGuiSortDirection sdir0 = ImGuiSortDirection_None;
    bool sdirty = false;
    run_sort(true, &scount, &scol0, &sdir0, &sdirty);
    assert(scount == 0 && sdirty);
    // Hover col 0 header first (TableHeader uses AllowOverlap which gates on HoveredIdPreviousFrame),
    // then click -> Ascending.
    io.AddMousePosEvent(40, 14);
    run_sort(false, &scount, &scol0, &sdir0, &sdirty);
    io.AddMouseButtonEvent(0, true);
    run_sort(false, &scount, &scol0, &sdir0, &sdirty);
    io.AddMouseButtonEvent(0, false);
    run_sort(true, &scount, &scol0, &sdir0, &sdirty);
    assert(scount == 1 && scol0 == 0 && sdir0 == ImGuiSortDirection_Ascending && sdirty);
    // Click col 0 again -> Descending.
    io.AddMouseButtonEvent(0, true);
    run_sort(false, &scount, &scol0, &sdir0, &sdirty);
    io.AddMouseButtonEvent(0, false);
    run_sort(true, &scount, &scol0, &sdir0, &sdirty);
    assert(scount == 1 && scol0 == 0 && sdir0 == ImGuiSortDirection_Descending);
    // Click col 0 third time -> None (tristate).
    io.AddMouseButtonEvent(0, true);
    run_sort(false, &scount, &scol0, &sdir0, &sdirty);
    io.AddMouseButtonEvent(0, false);
    run_sort(true, &scount, &scol0, &sdir0, &sdirty);
    assert(scount == 0);

    // 2. ListClipper: virtualizes 500 items and forces included item 400.
    int clipped_visited = 0;
    bool saw_400 = false;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({240, 120});
    ImGui::Begin("ClipWin", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGuiListClipper clipper;
    clipper.Begin(500, 20.0f);
    clipper.IncludeItemByIndex(400);
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            clipped_visited++;
            if (i == 400) saw_400 = true;
            ImGui::Dummy({100, 20});
        }
    }
    ImGui::End();
    ImGui::Render();
    assert(clipped_visited < 20 && saw_400);

    // 3. DragDrop: source -> preview -> delivery -> immediate clear.
    auto run_dd = [&](bool* out_src, bool* out_prev, int* out_deliv) {
        *out_src = false;
        *out_prev = false;
        *out_deliv = -1;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({300, 200});
        ImGui::Begin("DDWin", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::Selectable("ItemA", false, 0, {160, 22});
        if (ImGui::BeginDragDropSource()) {
            int val = 42;
            ImGui::SetDragDropPayload("NODE", &val, sizeof(val));
            *out_src = true;
            ImGui::EndDragDropSource();
        }
        ImGui::SetCursorScreenPos({10, 50});
        ImGui::Selectable("ItemB", false, 0, {160, 22});
        if (ImGui::BeginDragDropTarget()) {
            if (const ImGuiPayload* p = ImGui::AcceptDragDropPayload("NODE", ImGuiDragDropFlags_AcceptBeforeDelivery)) {
                *out_prev = p->IsPreview();
                if (p->IsDelivery())
                    *out_deliv = *(const int*)p->Data;
            }
            ImGui::EndDragDropTarget();
        }
        ImGui::End();
        ImGui::Render();
    };
    bool dd_src = false, dd_prev = false;
    int dd_deliv = -1;
    // Warm up DDWin (2 frames, matching main()) so HoveredWindow resolves before pressing ItemA.
    io.AddMousePosEvent(40, 14);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    io.AddMouseButtonEvent(0, true);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    assert(!dd_src && dd_deliv == -1);
    io.AddMousePosEvent(40, 60);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    assert(dd_src && !dd_prev && dd_deliv == -1);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    assert(dd_src && dd_prev && dd_deliv == -1);
    io.AddMouseButtonEvent(0, false);
    run_dd(&dd_src, &dd_prev, &dd_deliv);
    assert(dd_deliv == 42 && !ctx.DragDropActive);

    ImGui::DestroyContext();
}

void check_docking_builder_and_ini() {
    auto& ctx = *ImGui::CreateContext();
    auto& io = ctx.IO;
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.DisplaySize = {400, 300};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    const ImGuiID root_id = 0x1000;
    ImGuiID right_id = 0, central_id = 0, props_id = 0, outliner_id = 0;

    auto run_dock = [&](bool build) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("DockHost", nullptr, ImGuiWindowFlags_NoDecoration);
        if (build) {
            ImGui::DockBuilderAddNode(root_id, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodePos(root_id, {0, 0});
            ImGui::DockBuilderSetNodeSize(root_id, {400, 300});
            ImGui::DockBuilderSplitNode(root_id, ImGuiDir_Right, 0.25f, &right_id, &central_id);
            ImGui::DockBuilderSplitNode(right_id, ImGuiDir_Down, 0.60f, &props_id, &outliner_id);
            ImGui::DockBuilderDockWindow("Viewport", central_id);
            ImGui::DockBuilderDockWindow("Outliner", outliner_id);
            ImGui::DockBuilderDockWindow("Properties", props_id);
            ImGui::DockBuilderFinish(root_id);
        }
        ImGui::DockSpace(root_id, {0, 0}, ImGuiDockNodeFlags_None);
        ImGui::End();
        ImGui::Begin("Viewport"); ImGui::End();
        ImGui::Begin("Outliner"); ImGui::End();
        ImGui::Begin("Properties"); ImGui::End();
        ImGui::Render();
    };
    run_dock(true);
    run_dock(false);

    assert(ImGui::DockBuilderGetCentralNode(root_id) != nullptr);
    assert(ImGui::DockBuilderGetCentralNode(root_id)->ID == central_id);

    size_t ini_len = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory(&ini_len);
    assert(ini != nullptr && ini_len > 0);
    assert(strstr(ini, "[Docking][Data]") != nullptr);
    assert(strstr(ini, "DockSpace") != nullptr);
    assert(strstr(ini, "CentralNode=1") != nullptr);
    assert(strstr(ini, "Split=X") != nullptr);
    assert(strstr(ini, "Split=Y") != nullptr);

    // Reload into a fresh context and confirm central node & splits survive.
    std::string saved(ini, ini_len);
    ImGui::DestroyContext();

    auto& ctx2 = *ImGui::CreateContext();
    ctx2.IO.IniFilename = nullptr;
    ctx2.IO.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    ctx2.IO.DisplaySize = {400, 300};
    ctx2.IO.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    ImGui::LoadIniSettingsFromMemory(saved.c_str(), saved.size());
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({400, 300});
    ImGui::Begin("DockHost", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::DockSpace(root_id, {0, 0}, ImGuiDockNodeFlags_None);
    ImGui::End();
    ImGui::Render();
    assert(ImGui::DockBuilderGetNode(root_id) != nullptr);
    assert(ImGui::DockBuilderGetCentralNode(root_id) != nullptr);
    assert(ImGui::DockBuilderGetCentralNode(root_id)->ID == central_id);
    ImGui::DestroyContext();
}

void check_multiline_windows_and_table_reorder() {
    auto& ctx = *ImGui::CreateContext();
    auto& io = ctx.IO;
    io.IniFilename = nullptr;
    io.DisplaySize = {400, 300};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    // 1. Multi-window Z-order, focus, collapse, and Focus Scope.
    ImGuiID scope_seen = 0;
    bool back_focused = false, front_focused = false, front_open = true;
    auto run_wins = [&](bool collapse_back) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({20, 20}, ImGuiCond_Once);
        ImGui::SetNextWindowSize({180, 140}, ImGuiCond_Once);
        if (collapse_back)
            ImGui::SetNextWindowCollapsed(true, ImGuiCond_Always);
        if (ImGui::Begin("Back")) {
            back_focused = ImGui::IsWindowFocused();
            ImGui::PushFocusScope(0xABCD);
            scope_seen = ImGui::GetCurrentFocusScope();
            ImGui::PopFocusScope();
        }
        ImGui::End();

        ImGui::SetNextWindowPos({80, 20}, ImGuiCond_Once);
        ImGui::SetNextWindowSize({180, 140}, ImGuiCond_Once);
        if (ImGui::Begin("Front", &front_open)) {
            front_focused = ImGui::IsWindowFocused();
        }
        ImGui::End();
        ImGui::Render();
    };
    run_wins(false);
    run_wins(false);
    assert(scope_seen == 0xABCD);
    assert(front_focused && !back_focused);
    run_wins(true);
    assert(ctx.WindowsById.GetVoidPtr(ImHashStr("Back")) != nullptr);

    // 2. Table Hideable + DefaultHide + NoHide + Reorderable + TableSetColumnEnabled.
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({320, 200});
    ImGui::Begin("TblWin", nullptr, ImGuiWindowFlags_NoDecoration);
    if (ImGui::BeginTable(
            "##reord",
            3,
            ImGuiTableFlags_Reorderable | ImGuiTableFlags_Hideable | ImGuiTableFlags_Resizable)) {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_DefaultHide);
        ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_NoHide);
        ImGui::TableHeadersRow();
        assert((ImGui::TableGetColumnFlags(0) & ImGuiTableColumnFlags_IsEnabled) != 0);
        assert((ImGui::TableGetColumnFlags(1) & ImGuiTableColumnFlags_IsEnabled) == 0);
        assert((ImGui::TableGetColumnFlags(2) & ImGuiTableColumnFlags_IsEnabled) != 0);
        ImGui::TableSetColumnEnabled(1, true);
        ImGui::EndTable();
    }
    ImGui::End();
    ImGui::Render();

    // Next frame: column 1 is now enabled.
    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({320, 200});
    ImGui::Begin("TblWin", nullptr, ImGuiWindowFlags_NoDecoration);
    if (ImGui::BeginTable(
            "##reord",
            3,
            ImGuiTableFlags_Reorderable | ImGuiTableFlags_Hideable | ImGuiTableFlags_Resizable)) {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_DefaultHide);
        ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthStretch | ImGuiTableColumnFlags_NoHide);
        ImGui::TableHeadersRow();
        assert((ImGui::TableGetColumnFlags(1) & ImGuiTableColumnFlags_IsEnabled) != 0);
        ImGui::EndTable();
    }
    ImGui::End();
    ImGui::Render();

    // 3. InputTextMultiline accepts newlines on Enter.
    char buf[64] = "abc";
    auto run_ml = [&](bool focus) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({300, 160});
        ImGui::Begin("MLWin", nullptr, ImGuiWindowFlags_NoDecoration);
        if (focus)
            ImGui::SetKeyboardFocusHere();
        ImGui::InputTextMultiline("##ml", buf, sizeof(buf), {240, 80});
        ImGui::End();
        ImGui::Render();
    };
    run_ml(true);
    run_ml(false);
    io.AddKeyEvent(ImGuiKey_End, true);
    run_ml(false);
    io.AddKeyEvent(ImGuiKey_End, false);
    run_ml(false);
    io.AddKeyEvent(ImGuiKey_Enter, true);
    run_ml(false);
    io.AddKeyEvent(ImGuiKey_Enter, false);
    run_ml(false);
    io.AddInputCharacter('Z');
    run_ml(false);
    assert(strstr(buf, "\nZ") != nullptr);

    ImGui::DestroyContext();
}

int main() {
    assert(IMGUI_VERSION_NUM == 19310);
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {320, 240};
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    frame();
    frame();

    // A drag started outside stays there even if another button starts inside.
    assert(!move(io, 260));
    assert(!button(io, ImGuiMouseButton_Left, true));
    assert(!move(io, 40));
    assert(!button(io, ImGuiMouseButton_Right, true));
    button(io, ImGuiMouseButton_Left, false);
    assert(frame());
    assert(button(io, ImGuiMouseButton_Right, false));

    // A drag started inside still captures after crossing the window edge.
    assert(button(io, ImGuiMouseButton_Right, true));
    assert(move(io, 260));
    assert(button(io, ImGuiMouseButton_Left, true));
    assert(button(io, ImGuiMouseButton_Left, false));
    io.AddFocusEvent(false);
    assert(!frame());
    assert(!io.MouseDown[ImGuiMouseButton_Right]);

    io.AddFocusEvent(true);
    assert(move(io, 40));
    assert(button(io, ImGuiMouseButton_Left, true));
    assert(button(io, ImGuiMouseButton_Left, false));
    ImGui::DestroyContext();
    check_queued_input();
    check_button_frame();
    check_label_geometry();
    check_item_layout();
    check_child_scroll();
    check_layout_state();
    check_scrollbar();
    check_popup_cancel();
    check_nav();
    check_button_behavior();
    check_single_line_edit();
    check_texture_requests();
    check_widgets_and_numeric();
    check_table_sort_clipper_and_drag_drop();
    check_docking_builder_and_ini();
    check_multiline_windows_and_table_reorder();
}
