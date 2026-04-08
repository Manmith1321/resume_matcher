"""Generate personalised resume improvement suggestions."""
from typing import Dict, List


def generate_suggestions(resume_parsed: Dict, match_results: List[Dict]) -> Dict:
    """Return categorised suggestions based on resume analysis."""
    suggestions = {
        "critical": [],
        "improvements": [],
        "skills_to_add": [],
        "formatting": [],
        "ats_tips": [],
    }

    contact = resume_parsed["contact"]
    sections = resume_parsed["sections"]
    skills   = resume_parsed["skills"]
    wc       = resume_parsed["word_count"]
    yoe      = resume_parsed["years_of_experience"]
    score    = resume_parsed["completeness_score"]

    # ── Critical Issues ────────────────────────────────────────────────────────
    if not contact["email"]:
        suggestions["critical"].append("❌ No email address found. Always include a professional email.")
    if not contact["phone"]:
        suggestions["critical"].append("❌ No phone number detected. Add a contact number.")
    if not sections["experience"].strip():
        suggestions["critical"].append("❌ Work experience section appears missing or undetected.")
    if not sections["education"].strip():
        suggestions["critical"].append("❌ Education section missing. Include your highest qualification.")
    if wc < 200:
        suggestions["critical"].append(f"❌ Resume is too short ({wc} words). Aim for 400–800 words.")

    # ── Improvements ──────────────────────────────────────────────────────────
    if not contact["linkedin"]:
        suggestions["improvements"].append("🔗 Add your LinkedIn profile URL for recruiter visibility.")
    if not contact["github"]:
        suggestions["improvements"].append("🐙 Add a GitHub profile to showcase technical projects.")
    if not sections["summary"].strip():
        suggestions["improvements"].append("📝 Add a 2–3 sentence professional summary at the top.")
    if not sections["projects"].strip():
        suggestions["improvements"].append("🚀 Include a Projects section with 2–3 key achievements.")
    if not sections["certifications"].strip():
        suggestions["improvements"].append("🏆 List relevant certifications (AWS, Google, etc.).")
    if wc > 1200:
        suggestions["improvements"].append(f"✂️ Resume is long ({wc} words). Consider trimming to 1 page for <5 years experience.")

    # ── Skills to Add (based on top 3 matches) ────────────────────────────────
    skill_gaps = set()
    for result in match_results[:3]:
        for s in result["must_missing"]:
            skill_gaps.add(s)
        for s in result["nice_missing"]:
            skill_gaps.add(s)

    skill_gaps -= set(skills)
    for s in sorted(skill_gaps)[:8]:
        suggestions["skills_to_add"].append(f"📌 Consider learning/adding: **{s}**")

    # ── Formatting ────────────────────────────────────────────────────────────
    suggestions["formatting"].append("📐 Use consistent heading hierarchy (H1 > H2 > H3).")
    suggestions["formatting"].append("📅 Use consistent date formats: 'Jan 2022 – Mar 2024' or 'MM/YYYY'.")
    suggestions["formatting"].append("📏 Keep margins ≥ 0.5 inches and font size ≥ 10pt for readability.")
    suggestions["formatting"].append("🎨 Use a single accent colour sparingly — not distracting.")

    # ── ATS Tips ──────────────────────────────────────────────────────────────
    suggestions["ats_tips"].append("🤖 Mirror keywords from the specific job description you're applying to.")
    suggestions["ats_tips"].append("📄 Submit as PDF unless the job asks for .docx — preserve formatting.")
    suggestions["ats_tips"].append("🚫 Avoid tables, text boxes, and columns — ATS parsers often skip them.")
    suggestions["ats_tips"].append("📊 Use numbers to quantify achievements: 'improved speed by 40%'.")
    suggestions["ats_tips"].append("🔑 Include the exact job title from the posting in your summary.")

    # Top role suggestion
    if match_results:
        top = match_results[0]
        suggestions["top_match"] = {
            "role": top["role"],
            "score": top["score"],
            "missing": top["must_missing"][:4],
        }

    return suggestions
