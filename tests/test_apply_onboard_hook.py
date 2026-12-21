#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""apply_onboard_hook.py 的回归测试。

覆盖的是"改别人文件"这件事本身的风险面：
预检不写盘、双开关、幂等、整体回滚、缩进风格保持、各种 onLaunch 写法。

    python tests/test_apply_onboard_hook.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tools", "apply_onboard_hook.py")

APP_JSON = """{
  "pages": [
    "pages/index/index",
    "pages/live/live"
  ],
  "window": {
    "navigationBarTitleText": "FitGuide"
  }
}
"""

APP_JS = """App({
  globalData: { apiBase: 'https://example.com' },

  onLaunch: function (options) {
    const tip = '初始化 {fitguide} 客户端'
    console.log(tip)
  },

  onShow() {}
})
"""

ONBOARD_JS = """const NEXT_PAGE = ''

Page({
  onStart() {
    if (NEXT_PAGE) { wx.reLaunch({ url: NEXT_PAGE }) }
  }
})
"""


def run(repo, *flags):
    r = subprocess.run([sys.executable, SCRIPT, "--repo", repo] + list(flags),
                       capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class HookTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="hook_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self._write("app.json", APP_JSON)
        self._write("app.js", APP_JS)
        self._write(os.path.join("miniprogram", "pages", "onboard", "onboard.js"),
                    ONBOARD_JS)

    def _write(self, rel, text):
        path = os.path.join(self.dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _json(self):
        with open(os.path.join(self.dir, "app.json"), "r", encoding="utf-8") as f:
            return json.load(f)

    def _onboard(self):
        return read(os.path.join(self.dir, "miniprogram", "pages", "onboard", "onboard.js"))

    # ---------- 保护 ----------

    def test_legacy_hook_refuses_integrated_onboarding(self):
        self._write(os.path.join('lib','onboarding.js'),'// integrated onboarding')
        before=read(os.path.join(self.dir,'app.js'))
        code,_=run(self.dir,'--write','--i-have-permission')
        self.assertNotEqual(code,0)
        self.assertEqual(read(os.path.join(self.dir,'app.js')),before)

    def test_dry_run_does_not_write(self):
        before = read(os.path.join(self.dir, "app.js"))
        code, _ = run(self.dir)
        self.assertEqual(code, 0)
        self.assertEqual(read(os.path.join(self.dir, "app.js")), before)
        self.assertNotIn("pages/onboard/onboard", self._json()["pages"])

    def test_write_without_permission_refused(self):
        code, out = run(self.dir, "--write")
        self.assertEqual(code, 3)
        self.assertIn("i-have-permission", out)
        self.assertNotIn("pages/onboard/onboard", self._json()["pages"])

    # ---------- 正常路径 ----------

    def test_apply_appends_page_and_keeps_home(self):
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 0)
        pages = self._json()["pages"]
        self.assertEqual(pages[0], "pages/index/index")   # 启动页不许变
        self.assertEqual(pages[-1], "pages/onboard/onboard")

    def test_apply_injects_into_onlaunch_head(self):
        run(self.dir, "--write", "--i-have-permission")
        src = read(os.path.join(self.dir, "app.js"))
        self.assertIn("fitguide-onboard-hook:begin", src)
        self.assertIn("wx.getStorageSync('fitguide_plan')", src)
        # 原有语句必须完整保留
        self.assertIn("const tip = '初始化 {fitguide} 客户端'", src)
        # 插入点必须在 onLaunch 的第一条语句之前
        self.assertLess(src.index("fitguide-onboard-hook:begin"),
                        src.index("const tip ="))

    def test_next_page_points_to_real_home(self):
        run(self.dir, "--write", "--i-have-permission")
        self.assertIn("const NEXT_PAGE = '/pages/index/index'", self._onboard())

    def test_idempotent(self):
        run(self.dir, "--write", "--i-have-permission")
        first = (self._json(), read(os.path.join(self.dir, "app.js")), self._onboard())
        run(self.dir, "--write", "--i-have-permission")
        second = (self._json(), read(os.path.join(self.dir, "app.js")), self._onboard())
        self.assertEqual(first, second)
        self.assertEqual(read(os.path.join(self.dir, "app.js")).count(
            "fitguide-onboard-hook:begin"), 1)

    def test_revert_restores_originals(self):
        run(self.dir, "--write", "--i-have-permission")
        code, _ = run(self.dir, "--revert", "--write", "--i-have-permission")
        self.assertEqual(code, 0)
        self.assertEqual(read(os.path.join(self.dir, "app.json")), APP_JSON)
        self.assertEqual(read(os.path.join(self.dir, "app.js")), APP_JS)
        self.assertEqual(self._onboard(), ONBOARD_JS)

    # ---------- 失败必须不留半改 ----------

    def test_missing_onlaunch_leaves_everything_untouched(self):
        self._write("app.js", "App({\n  globalData: {}\n})\n")
        before = (read(os.path.join(self.dir, "app.json")),
                  read(os.path.join(self.dir, "app.js")))
        code, out = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 1)
        self.assertIn("onLaunch", out)
        after = (read(os.path.join(self.dir, "app.json")),
                 read(os.path.join(self.dir, "app.js")))
        self.assertEqual(before, after)

    def test_no_pages_leaves_everything_untouched(self):
        self._write("app.json", '{"window":{}}\n')
        before = read(os.path.join(self.dir, "app.json"))
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 1)
        self.assertEqual(read(os.path.join(self.dir, "app.json")), before)

    def test_invalid_json_aborts(self):
        self._write("app.json", '{\n  // 注释不是合法 JSON\n  "pages": []\n}\n')
        before = read(os.path.join(self.dir, "app.json"))
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 1)
        self.assertEqual(read(os.path.join(self.dir, "app.json")), before)

    # ---------- 格式兼容 ----------

    def test_keeps_two_space_indent(self):
        run(self.dir, "--write", "--i-have-permission")
        text = read(os.path.join(self.dir, "app.json"))
        self.assertIn('\n  "pages": [', text)

    def test_keeps_four_space_indent(self):
        self._write("app.json", json.dumps(
            {"pages": ["pages/index/index"]}, ensure_ascii=False, indent=4) + "\n")
        run(self.dir, "--write", "--i-have-permission")
        self.assertIn('\n    "pages": [', read(os.path.join(self.dir, "app.json")))

    def test_compact_json_stays_compact(self):
        self._write("app.json", '{"pages":["pages/index/index"]}')
        run(self.dir, "--write", "--i-have-permission")
        text = read(os.path.join(self.dir, "app.json"))
        self.assertNotIn("\n", text.strip())
        self.assertIn("pages/onboard/onboard", text)

    def test_es6_method_shorthand(self):
        self._write("app.js", "App({\n  onLaunch(options) {\n    console.log(1)\n  }\n})\n")
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 0)
        src = read(os.path.join(self.dir, "app.js"))
        self.assertLess(src.index("hook:begin"), src.index("console.log(1)"))

    def test_arrow_function(self):
        self._write("app.js", "App({\n  onLaunch: (o) => {\n    console.log(1)\n  }\n})\n")
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 0)
        self.assertIn("fitguide-onboard-hook:begin", read(os.path.join(self.dir, "app.js")))

    def test_braces_inside_strings_do_not_confuse_matching(self):
        self._write("app.js",
                    'App({\n  onLaunch: function () {\n'
                    '    const s = "a}b{c"\n    console.log(s)\n  }\n})\n')
        code, _ = run(self.dir, "--write", "--i-have-permission")
        self.assertEqual(code, 0)
        src = read(os.path.join(self.dir, "app.js"))
        self.assertLess(src.index("hook:begin"), src.index('const s ='))

    def test_js_syntax_ok_after_patch(self):
        if not shutil.which("node"):
            self.skipTest("没有 node，跳过语法校验")
        run(self.dir, "--write", "--i-have-permission")
        for rel in ("app.js", os.path.join("miniprogram", "pages", "onboard", "onboard.js")):
            r = subprocess.run(["node", "--check", os.path.join(self.dir, rel)],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
