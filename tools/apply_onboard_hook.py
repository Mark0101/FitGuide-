#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 onboard 资料页接进小程序：改 app.json + app.js（他人维护的文件）。

设计原则
--------
1. **双开关**：必须同时给 ``--write`` 和 ``--i-have-permission`` 才会写盘。
   只给 ``--write`` 会被拒绝，避免误改。
2. **自动备份 + 校验 + 回滚**：改前存 ``.bak``，改后校验 JSON / JS 语法，
   任何一步失败立即还原，不留半改状态。
3. **幂等**：重复执行不会重复插入；检测到已有标记就跳过。
4. **只增不减**：app.json 只往 pages 数组**追加**一项，不重排、不删；
   app.js 只在 onLaunch 函数体**开头插入**一段带标记的代码，不删任何原语句。
5. **首页路径自动推断**：从 app.json 原始的 ``pages[0]`` 得到真实首页，
   写进 onboard.js 的 NEXT_PAGE，不需要人工填。

用法
----
    # 先看会改什么，不写盘
    python tools/apply_onboard_hook.py --repo /path/to/FitGuide-

    # 确认后真正执行
    python tools/apply_onboard_hook.py --repo /path/to/FitGuide- --write --i-have-permission

    # 撤销（从 .bak 还原）
    python tools/apply_onboard_hook.py --repo /path/to/FitGuide- --revert --write --i-have-permission
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

PAGE_PATH = "pages/onboard/onboard"
HOOK_BEGIN = "/* fitguide-onboard-hook:begin */"
HOOK_END = "/* fitguide-onboard-hook:end */"
STORAGE_KEY = "fitguide_plan"


class PatchError(Exception):
    pass

def miniapp_dir(root):
    """app.json 可能直接在仓库根，也可能在 miniprogram/ 下（本仓库是后者）。"""
    if os.path.exists(os.path.join(root, "app.json")):
        return root
    nested = os.path.join(root, "miniprogram")
    if os.path.exists(os.path.join(nested, "app.json")):
        return nested
    raise PatchError("在 %s 和 %s 下都找不到 app.json" % (root, nested))


# ---------------------------------------------------------------- app.json

def patch_app_json(app, dry):
    """在 pages 数组末尾追加 onboard 页，返回 (changed, added)。"""
    path = os.path.join(app, "app.json")
    if not os.path.exists(path):
        raise PatchError("找不到 %s" % path)

    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        # 小程序 app.json 偶尔带注释，严格解析失败时不做任何猜测
        raise PatchError("app.json 不是合法 JSON（%s），为避免破坏文件已中止" % e)

    pages = data.get("pages")
    if not isinstance(pages, list) or not pages:
        raise PatchError("app.json 里没有可用的 pages 数组")

    home = pages[0]
    if PAGE_PATH in pages:
        return False, home, pages

    if dry:
        return True, home, pages + [PAGE_PATH]

    pages.append(PAGE_PATH)
    data["pages"] = pages
    out = json.dumps(data, ensure_ascii=False, indent=2) + "\n"

    # 保持原文件的缩进风格：原文件用 4 空格就跟着用 4 空格
    if re.search(r'^\s{4}"', raw, re.M) and not re.search(r'^\s{2}"', raw, re.M):
        out = json.dumps(data, ensure_ascii=False, indent=4) + "\n"
    # 原文件若是紧凑单行，不强行美化
    if "\n" not in raw.strip():
        out = json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    backup(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    return True, home, pages


# ---------------------------------------------------------------- app.js

def find_onlaunch_body(src):
    """定位 onLaunch 的函数体，返回 (body_start, body_end) 两个下标。

    兼容 `onLaunch: function () {`、`onLaunch: function() {`、
    `onLaunch(options) {`、`onLaunch: (options) => {` 等写法。
    """
    pat = re.compile(
        r"onLaunch\s*(?::\s*)?(?:function\s*)?\([^)]*\)\s*(?:=>\s*)?\{"
    )
    m = pat.search(src)
    if not m:
        raise PatchError("app.js 里找不到 onLaunch 方法，无法安全插入")

    start = m.end()          # 紧跟 `{` 之后
    depth = 1
    i = start
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i
        elif ch in "\"'`":
            # 跳过字符串，避免字符串里的花括号干扰计数
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    break
                i += 1
        i += 1
    raise PatchError("onLaunch 函数体括号不配对，已中止（不冒破坏文件的风险）")


def patch_app_js(app, dry):
    path = os.path.join(app, "app.js")
    if not os.path.exists(path):
        raise PatchError("找不到 %s" % path)

    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    if HOOK_BEGIN in src:
        return False, "已存在接入标记，跳过"

    start, _end = find_onlaunch_body(src)

    block = (
        "\n"
        "    %s\n"
        "    // 首次进入引导：还没填过身高/体重/年龄，先去资料页\n"
        "    try {\n"
        "      if (!wx.getStorageSync('%s')) {\n"
        "        setTimeout(() => wx.reLaunch({ url: '/%s' }), 0)\n"
        "      }\n"
        "    } catch (e) {}\n"
        "    %s\n"
    ) % (HOOK_BEGIN, STORAGE_KEY, PAGE_PATH, HOOK_END)

    if dry:
        return True, "将在 onLaunch 开头插入 " + str(block.count("\n") - 2) + " 行"

    patched = src[:start] + block + src[start:]
    backup(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(patched)

    if not js_syntax_ok(path):
        restore(path)
        raise PatchError("改完 app.js 语法校验失败，已自动回滚")
    return True, "已在 onLaunch 开头插入首次进入判断"


# ---------------------------------------------------------------- onboard.js

def patch_next_page(app, home, dry, next_page=None):
    """把 onboard.js 的 NEXT_PAGE 指向指定页；未指定时用 pages[0]。"""
    rel = onboard_js(app)
    if not rel:
        return False, "未找到 onboard.js（跳过）"
    path = os.path.join(app, rel)

    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    target = next_page or ("/" + home)
    m = re.search(r"^const NEXT_PAGE = '([^']*)'", src, re.M)
    if not m:
        return False, "NEXT_PAGE 常量格式不符，未改动（请手工确认）"
    if m.group(1) == target:
        return False, "NEXT_PAGE 已经是 %s" % target
    if dry:
        return True, "NEXT_PAGE: '%s' -> '%s'" % (m.group(1), target)

    patched = src[:m.start()] + ("const NEXT_PAGE = '%s'" % target) + src[m.end():]
    backup(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(patched)
    if not js_syntax_ok(path):
        restore(path)
        raise PatchError("改完 onboard.js 语法校验失败，已自动回滚")
    return True, "NEXT_PAGE 指向 %s" % target


# ---------------------------------------------------------------- 工具

def onboard_js(app):
    """onboard.js 相对小程序根的路径；兼容多套一层 miniprogram/ 的仓库。"""
    for rel in (os.path.join("pages", "onboard", "onboard.js"),
                os.path.join("miniprogram", "pages", "onboard", "onboard.js")):
        path = os.path.join(app, rel)
        if os.path.exists(path) or os.path.exists(path + ".bak"):
            return rel
    return None


def targets(app):
    rels = ["app.json", "app.js"]
    ob = onboard_js(app)
    if ob:
        rels.append(ob)
    return rels


def snapshot(app):
    """把待改文件读进内存，用于执行失败时整体回滚（保证不留半改状态）。"""
    snap = {}
    for rel in targets(app):
        path = os.path.join(app, rel)
        if os.path.exists(path):
            with open(path, "rb") as f:
                snap[rel] = f.read()
    return snap


def rollback_to(app, snap):
    restored = []
    for rel, data in snap.items():
        path = os.path.join(app, rel)
        with open(path, "wb") as f:
            f.write(data)
        restored.append(rel)
    return restored


def backup(path):
    bak = path + ".bak"
    if not os.path.exists(bak):        # 不覆盖原始备份，便于多次回滚
        shutil.copy2(path, bak)


def restore(path):
    bak = path + ".bak"
    if os.path.exists(bak):
        shutil.copy2(bak, path)


def js_syntax_ok(path):
    """有 node 就做语法检查；没有则跳过（不因此阻断流程）。"""
    node = shutil.which("node")
    if not node:
        return True
    try:
        r = subprocess.run([node, "--check", path],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            sys.stderr.write((r.stderr or "")[:600] + "\n")
        return r.returncode == 0
    except Exception:
        return True


def do_revert(app):
    touched = []
    for rel in targets(app):
        path = os.path.join(app, rel)
        bak = path + ".bak"
        if os.path.exists(bak):
            shutil.copy2(bak, path)
            touched.append(rel)
    return touched


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="接入 onboard 资料页（改 app.json / app.js）")
    ap.add_argument("--repo", required=True, help="仓库根目录（含 app.json 的那一层）")
    ap.add_argument("--write", action="store_true", help="真正写盘")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="确认已获得原作者许可")
    ap.add_argument("--revert", action="store_true", help="从 .bak 还原")
    ap.add_argument("--next-page", default=None,
                    help="提交后跳去的页面，如 /pages/plan/plan；默认用 pages[0]")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.repo)
    if not os.path.isdir(root):
        print("仓库目录不存在：%s" % root)
        return 2
    try:
        app = miniapp_dir(root)
    except PatchError as e:
        print("预检失败：%s" % e)
        return 1

    if os.path.isfile(os.path.join(app, 'lib', 'onboarding.js')):
        print('This project already uses integrated onboarding; the legacy hook must not overwrite it.')
        return 1

    if not args.write:
        print("【预演模式】只显示将要做的事，不写任何文件。\n")
    elif not args.i_have_permission:
        print("拒绝执行：写入他人维护的文件需要同时确认许可。\n"
              "请追加 --i-have-permission（已获得作者同意时）。")
        return 3

    if args.revert:
        done = do_revert(app)
        print("已从 .bak 还原：" + (", ".join(done) if done else "（没有可还原的备份）"))
        return 0

    dry = not args.write

    # ---- 阶段一：全量预检（不写盘），任何一个文件做不到就整体退出 ----
    try:
        ch, home, _pages = patch_app_json(app, dry=True)
        preview = [("app.json", ch,
                    "pages 追加 %s（首页仍为 %s）" % (PAGE_PATH, home) if ch
                    else "已包含 %s，无需改动" % PAGE_PATH)]
        ok, msg = patch_app_js(app, dry=True)
        preview.append(("app.js", ok, msg))
        ok, msg = patch_next_page(app, home, dry=True, next_page=args.next_page)
        preview.append(("onboard.js", ok, msg))
    except PatchError as e:
        print("\n预检失败（未写任何文件）：%s" % e)
        return 1

    if dry:
        print("目标目录：%s\n" % app)
        for name, changed, msg in preview:
            print("  [%s] %-12s %s" % ("改动" if changed else "跳过", name, msg))
        print()
        print("以上为预演。确认无误后加 --write --i-have-permission 执行。")
        return 0

    # ---- 阶段二：执行，失败则整体回滚到执行前 ----
    snap = snapshot(app)
    plan = []
    try:
        changed, home, pages = patch_app_json(app, dry=False)
        plan.append(("app.json", changed,
                     "pages 追加 %s（首页仍为 %s）" % (PAGE_PATH, home) if changed
                     else "已包含 %s，无需改动" % PAGE_PATH))
        ok, msg = patch_app_js(app, dry=False)
        plan.append(("app.js", ok, msg))
        ok, msg = patch_next_page(app, home, dry=False, next_page=args.next_page)
        plan.append(("onboard.js", ok, msg))
    except (PatchError, OSError) as e:
        restored = rollback_to(app, snap)
        print("\n执行失败：%s" % e)
        print("已整体回滚到执行前状态：%s" % ", ".join(restored))
        return 1

    print("目标目录：%s\n" % app)
    for name, changed, msg in plan:
        print("  [%s] %-12s %s" % ("改动" if changed else "跳过", name, msg))

    print()
    print("已完成。备份文件为同目录下的 *.bak，回滚：--revert --write --i-have-permission")
    print("提醒：改了 app.json 的 pages 后，需要重新编译小程序才会生效。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
