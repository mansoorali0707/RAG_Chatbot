"""Creates data/pdfs/sample_manual.pdf: a 3-page fake product manual with known facts.

Known answers for testing:
  battery life  -> 12 hours (page 1)
  charging      -> 2 hours, USB-C cable (page 2)
  red light     -> replace filter FC-77 (page 3)
  warranty      -> 24 months (page 3)
  price         -> NOT in the document (should get "I don't know")
"""
import pymupdf

PAGES = [
    "Acme Widget 3000 - Overview\n\nThe Acme Widget 3000 is a portable water purifier. "
    "It weighs 450 grams and holds 1.5 liters of water. The battery lasts 12 hours on a full charge.",
    "Installation\n\nTo install the Widget, first remove the cap and insert the filter cartridge. "
    "Press the green button for three seconds to start the pump. "
    "Charging takes 2 hours using the USB-C cable included in the box.",
    "Troubleshooting\n\nIf the red light blinks, the filter cartridge must be replaced. "
    "Replacement cartridges are model FC-77. The warranty covers defects for 24 months from purchase.",
]

doc = pymupdf.open()
for text in PAGES:
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 760), text, fontsize=12)
doc.save("data/pdfs/sample_manual.pdf")
print("created data/pdfs/sample_manual.pdf")
