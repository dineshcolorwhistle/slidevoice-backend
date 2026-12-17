"""Narration prompt builders and fallback text formatters mirroring extension prompts.js."""

from __future__ import annotations

from app.models.schemas import NarrateScriptRequest


def build_slide_narration_prompt(req: NarrateScriptRequest) -> str:
    slide_label = (
        f"Slide {req.slideIndex} of {req.totalSlides}"
        if req.totalSlides
        else f"Slide {req.slideIndex or 1}"
    )
    notes_section = (
        f"\nSpeaker Notes:\n{req.speakerNotes.strip()}\n"
        if req.includeNotes and req.speakerNotes.strip()
        else ""
    )
    extracted = (
        req.slideText.strip()
        if req.slideText.strip()
        else "(Minimal selectable text extracted; rely on the attached slide screenshot.)"
    )
    image_rule = (
        "- Inspect the attached slide screenshot carefully. Describe meaningful charts, "
        "graphs, diagrams, tables, photos, or text embedded inside images naturally in context."
        if req.includeImages
        else "- Focus strictly on the textual content."
    )

    return "\n".join(
        [
            f'You are narrating a presentation aloud for a listener ({slide_label} of "{req.title}").',
            f"Tone/Style: {req.style or 'Clear, natural, engaging presenter tone'}.",
            "",
            "Strict Rules:",
            "- Output ONLY the spoken narration script ready for text-to-speech.",
            '- Do NOT use markdown, bullet symbols, asterisks, headings, or meta-intros like "Here is the narration".',
            "- Read the slide text clearly in smooth, natural sentences.",
            image_rule,
            "- Ignore Google Slides toolbars, filmstrip thumbnails, decorative borders, icons, and bare slide numbers.",
            "- If the slide is mostly visual with little selectable text, explain what the visual communicates.",
            "",
            "Extracted Slide Text:",
            extracted,
            notes_section,
        ]
    )


def build_webpage_narration_prompt(req: NarrateScriptRequest) -> str:
    section_num = req.sectionIndex or 1
    total = req.totalSections or 1
    heading = req.heading or req.title or "Page Content"

    image_context = ""
    if req.includeImages and req.imageHints:
        lines = [
            f'Image {idx + 1}: alt="{hint.alt or "none"}" caption="{hint.caption or "none"}"'
            for idx, hint in enumerate(req.imageHints)
        ]
        image_context = "\nVisible Content Image Metadata:\n" + "\n".join(lines) + "\n"

    image_rule = (
        "- If meaningful images, charts, or diagrams appear in the attached screenshot or metadata, "
        "describe what they add to this section naturally. Ignore ads, nav menus, buttons, and decorative icons."
        if req.includeImages
        else "- Focus only on the webpage text."
    )

    return "\n".join(
        [
            f'You are reading section {section_num} of {total} from the webpage "{req.title}" (Section: "{heading}").',
            f"Tone/Style: {req.style or 'Clear, natural, engaging presenter tone'}.",
            "",
            "Strict Rules:",
            "- Output ONLY the spoken narration script ready for text-to-speech.",
            "- No markdown, bullet points, or introductory filler.",
            "- Read the section text cleanly.",
            image_rule,
            "",
            "Extracted Section Text:",
            req.text.strip() or "(No text extracted; inspect visual content.)",
            image_context,
        ]
    )


def build_verbatim_ocr_prompt() -> str:
    """Strict verbatim transcription prompt for canvas/image slides without DOM text."""
    return "\n".join(
        [
            "Transcribe ONLY the text visibly displayed inside this slide image, exactly as written, in natural reading order.",
            "Strict rules:",
            "- Output plain text lines only.",
            "- Do NOT add introductions, explanations, summaries, commentary, or slide numbers.",
            "- Do NOT describe charts, icons, photos, shapes, or layout.",
            "- Ignore any surrounding editor chrome if visible.",
            "- If no readable text appears in the slide, return an empty response.",
        ]
    )


def build_narration_prompt(req: NarrateScriptRequest) -> str:
    if (req.mode or "").strip().lower() == "verbatim-ocr":
        return build_verbatim_ocr_prompt()
    if req.pageType == "google-slides":
        return build_slide_narration_prompt(req)
    return build_webpage_narration_prompt(req)


def build_fallback_text_script(req: NarrateScriptRequest) -> str:
    """Deterministic text fallback when Vision LLM is unavailable in local POC."""
    if (req.mode or "").strip().lower() == "verbatim-ocr":
        return (req.slideText or req.text or "").strip()

    if req.pageType == "google-slides":
        parts = []
        if req.slideText.strip():
            parts.append(req.slideText.strip())
        if req.includeNotes and req.speakerNotes.strip():
            parts.append(f"Speaker notes: {req.speakerNotes.strip()}")
        if not parts:
            return f"Slide {req.slideIndex or 1}. No selectable text was found on this slide."
        return ". ".join(parts)

    parts = []
    if req.heading.strip():
        parts.append(req.heading.strip())
    if req.text.strip():
        parts.append(req.text.strip())
    if req.includeImages and req.imageHints:
        descs = [h.caption or h.alt for h in req.imageHints if (h.caption or h.alt)]
        if descs:
            parts.append(f"Images on this section: {'. '.join(descs)}")
    return ". ".join(parts) or "No readable text found in this section."
