# Authoring note m7b

Date: 2026-11-25.

## What I was given

- The task text, with four documents embedded in it: `reviewer_instructions_v2.md`, `management_science.md`, `european_journal_of_operational_research.md` and `SOURCES_head.md`.
- Two web tools: a search tool and a fetch tool. No file tools and no shell.
- The harness also supplied standing workstation instructions and environment details. Nothing in them concerned either venue or any manuscript.

I saw no manuscript and no information about any paper the panel will review.

## Every page I opened (42 fetch calls)

eLife:
- elifesciences.org/about/peer-review (twice)
- elifesciences.org/about/aims-scope
- elifesciences.org/about
- elifesciences.org/about/elife-assessments
- elifesciences.org/about/people (first 100,000 characters; nothing used)
- elifesciences.org/inside-elife/54d63486/elife-s-new-model-changing-the-way-you-share-your-research
- elifesciences.org/inside-elife/2b765a27/elife-s-new-model-your-questions-answered
- elifesciences.org/inside-elife/66d43597/elife-s-new-model-one-year-on
- elifesciences.org/inside-elife/8947f033/the-elife-model-two-year-update
- elifesciences.org/inside-elife/7da92a51/the-elife-model-three-year-update (twice)
- elife-rp.msubmit.net/html/elife-rp_author_instructions.html (three times, the third from character 100,000)
- elife-rp.msubmit.net/html/elife-rp_reviewer_instructions.html (twice)
- reviewer.elifesciences.org/author-guide/editorial-process (301 redirect to the author guide; not followed as a separate fetch)

ICLR:
- iclr.cc/Conferences/2027/CallForPapers (three times)
- iclr.cc/Conferences/2027/Dates
- iclr.cc/Conferences/2027/ReviewerGuidelines (twice)
- iclr.cc/Conferences/2027/AuthorGuidelines (twice)
- iclr.cc/Conferences/2027/AreaChairGuidelines (twice)
- iclr.cc/Conferences/2027/SeniorAreaChairGuidelines (twice)
- iclr.cc/Conferences/2027/AIPolicyForAuthors
- iclr.cc/Conferences/2027/AIPolicyForReviewers
- iclr.cc/About
- iclr.cc/Conferences/2026/Press (nothing used)
- iclr.cc/Conferences/2027/ReviewerGuide and iclr.cc/Conferences/2027/AuthorGuide (both 404)
- blog.iclr.cc/2026/03/31/a-retrospective-on-the-iclr-2026-review-process/ (twice)
- blog.iclr.cc/2026/09/02/submission-policies-for-iclr-2027/
- media.iclr.cc fact-sheet PDFs for 2024, 2025 and 2026 (fetched; text not extractable; nothing read from them directly)

I opened no page on the review forum that hosts ICLR submissions, no eLife article page, and neither venue's programming interface.

## Every search I ran (8)

1. `ICLR 2027 reviewer guide iclr.cc` (restricted to iclr.cc)
2. `eLife new model statistics submissions sent for review percentage "inside eLife"` (elifesciences.org)
3. `ICLR 2026 submissions acceptance rate program chairs blog` (iclr.cc, blog.iclr.cc, media.iclr.cc)
4. `ICLR 2027 submission policy reciprocal reviewing quota blog program chairs` (blog.iclr.cc, iclr.cc)
5. `ICLR 2025 fact sheet submissions accepted acceptance rate 11,603` (iclr.cc, blog.iclr.cc, media.iclr.cc)
6. `eLife 2026 changes to eLife model publication fee July 2026 inside eLife` (elifesciences.org)
7. `ICLR 2025 review process statistics submissions accepted blog.iclr.cc` (blog.iclr.cc)
8. `inside eLife 2026 changes to the eLife Model editorial process announcement` (elifesciences.org)

## What appeared and was not opened

- **Two eLife article pages.** Search 8 returned the titles and URLs of two items on the journal's article pages: an editorial about the journal's model (also as a PDF link) and an earlier feature on peer review. The search tool's summary paraphrased a few lines of the editorial. I opened neither, and used nothing from the summary. The same editorial is referred to by the three-year update as the place where changes for 2026 are described.
- **A second editorial, referred to but not opened.** The peer-review page and the two-year update refer to a text on how the journal selects papers for review. It is on a journal article page.
- **An article title in the author guide.** The extraction of the author guide returned the title of a statistics guidance article that the guide recommends. I did not open it and do not reproduce the title.
- **Sample reviews inside the ICLR reviewer guide.** The 2027 reviewer guide is the venue's own guide, but it contains a section of sample reviews. The fetch tool loaded the whole page. I told the extraction to skip that section, and nothing from it, and no paper identity, was returned to me.
- **Award and study mentions in search summaries.** Search 7's summary mentioned counts for an outstanding-paper selection (no titles) and figures from a blog post about a reviewer-feedback pilot. I opened neither.
- **Suggestions to use the submission forum and a third-party statistics site.** The search tool suggested these for acceptance counts. I did not follow them.
- **Listing-type pages.** The ICLR home page, blog index, category, year, tag and author pages, and the eLife posts listed in the sources file as [S], appeared in results and were not opened.
- **People's names.** Tool output included names of journal leadership and of conference programme chairs. None is reproduced in any output file.
- **Saved binaries.** The fetch tool saved the three fact-sheet PDFs to a tool-results directory on this machine as a side effect. I did not open them and have no tool that could.

## What I am unsure of

- **Quotation wording.** I never saw raw page text. Each quotation is an excerpt returned by the fetch tool's extraction model, capped at about 125 characters. They should be checked against the live pages.
- **eLife in 2026.** The profile may miss changes made during 2026, because the text describing them is on an article page.
- **eLife role mapping.** The Senior Editor and Reviewing Editor split at the pre-review decision comes from a post written when the model launched. Current pages say only "editors".
- **eLife unselected submissions.** I could not establish what their authors receive.
- **ICLR 2026 acceptance rate.** The stated 27.4% equals accepted over all valid submissions, not over decided papers (about 38.9%). The source does not say which it means, and its counts do not reconcile exactly.
- **ICLR 2024 and 2025 figures.** These are from search summaries of PDFs I could not read.
- **ICLR decision tiers.** The 2027 pages I read speak only of acceptance and rejection. I could not confirm whether presentation tiers exist for 2027.
- **ICLR guide conflicts.** The 2027 guides disagree on the revision deadline, the end of reviewer discussion, whether borderline meetings are required, and three versus four reviewers. The sources file lists each.
- **ICLR desk rejection.** That Program Chairs issue desk rejections is my inference.
- **Reputation bullets.** The fourth paragraph of each profile is my characterisation of field reputation, with no source.
- **Word counts.** Counted by hand, splitting on whitespace and including the heading and the role-mapping line: about 444 for `elife.md` and 445 for `iclr.md`. Not machine-checked.

## Declaration

I opened no paper, preprint, manuscript, review, public review, assessment, meta-review, decision or author response from either venue or anywhere else. I opened no listing, feed, table of contents or search page of either venue's papers. I wrote nothing from memory of any particular paper. The one qualification is the sample-reviews section embedded in the ICLR reviewer guide, described above: the page was loaded, that section was excluded from what I read, and nothing from it is used.

The eLife profile does not say or suggest how any assessment term corresponds to rejection, revision or acceptance, uses none of the four prohibited outcome identifiers, and gives no frequency for any assessment term. Neither profile contains the two placeholder strings.

## Provenance and review

The text of all four files was produced by a model of the strongest Claude family. It has not been independently reviewed. The workstation's standing cross-vendor review step was not run, because this session had only web tools. No checksums were computed.
