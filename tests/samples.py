"""A small page with a paragraph, a table with caption and note, and another paragraph."""

from evidence_rag.layout import Block, PageLayout


def block(text, box, kind="text", lines=None):
    return Block(text, box, kind, 10.0, lines or [box])


PAGE = PageLayout(600, 800, [
    block("The hydraulic pump works at 3000 psi.", (50, 50, 550, 90)),
    block("Table 4: Torque of the bolts", (50, 120, 300, 132)),
    block("Bolt | Torque\nM8 | 25 Nm\nM10 | 49 Nm", (50, 140, 550, 200), "table",
          [(50, 140, 550, 160), (50, 160, 550, 180), (50, 180, 550, 200)]),
    block("Note: values for dry threads.", (50, 206, 300, 216)),
    block("Another paragraph about the landing gear.", (50, 300, 550, 340)),
])
