# fix_fillcolor.py
content = open('dashboard/app.py', encoding='utf-8').read()

old = """                    fillcolor = color.replace(
                        ")", ", 0.05)").replace("rgb", "rgba")
                        if "rgb" in color else
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.05)"
                    ),"""

new = """                    fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.05)"
                    ),"""

if old in content:
    fixed = content.replace(old, new)
    open('dashboard/app.py', 'w', encoding='utf-8').write(fixed)
    print("Fixed — line 760 fillcolor patched")
else:
    print("Pattern not found")