# fix_colors.py — fixes both Plotly color errors

content = open('dashboard/app.py', encoding='utf-8').read()
fixes = 0

# ── Fix 1: Box plot fillcolor ─────────────────
old1 = """                    fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.15)"
                    ),"""

new1 = """                    fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.15)"
                        if len(color) == 7 and color.startswith('#')
                        else "rgba(100,100,100,0.15)"
                    ),"""

if old1 in content:
    content = content.replace(old1, new1)
    print("  ✓  Box plot fillcolor fixed")
    fixes += 1

# ── Fix 2: Radar chart fillcolor ─────────────
old2 = """                fillcolor = color + "22","""

new2 = """                fillcolor = (
                    f"rgba({int(color[1:3],16)},"
                    f"{int(color[3:5],16)},"
                    f"{int(color[5:7],16)},0.13)"
                    if len(color) == 7 and color.startswith('#')
                    else "rgba(100,100,100,0.13)"
                ),"""

if old2 in content:
    content = content.replace(old2, new2)
    print("  ✓  Radar chart fillcolor fixed")
    fixes += 1

# ── Fix 3: also fix the box plot fillcolor ────
# that was originally broken differently
old3 = """                    fillcolor     = color.replace(
                            "#", "rgba(").rstrip(")") + ",0.15)"
                        if len(color) == 7
                        else color,"""

new3 = """                    fillcolor = (
                        f"rgba({int(color[1:3],16)},"
                        f"{int(color[3:5],16)},"
                        f"{int(color[5:7],16)},0.15)"
                        if len(color) == 7 and color.startswith('#')
                        else "rgba(100,100,100,0.15)"
                    ),"""

if old3 in content:
    content = content.replace(old3, new3)
    print("  ✓  Box plot fillcolor (original pattern) fixed")
    fixes += 1

open('dashboard/app.py', 'w', encoding='utf-8').write(content)
print(f"\n  ✓  Saved — {fixes} fix(es) applied")
print("  Now run: streamlit run dashboard/app.py")