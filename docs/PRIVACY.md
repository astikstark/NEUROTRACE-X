# NEUROTRACE X — Privacy, Security & DPDP Compliance Architecture

## 1. Data Minimization & Non-Retention of Raw Media
- **Default Policy (`RETAIN_RAW_RECORDINGS=false`):** Uploaded audio recordings and walking videos are never stored permanently on disk or inside the database.
- **Ephemeral Processing (`secure_temp_file`):** Incoming media bytes are written to randomized temporary files inside `TEMP_UPLOAD_DIR` and unlinked immediately inside a `finally` block as soon as numerical features are extracted. Startup and shutdown hooks also purge any orphaned temporary files.
- **Pseudonymization:** Participants are identified solely via non-PII `subject_code` strings (e.g., `PARTICIPANT-001`) and broad optional `age_band` brackets rather than real names, email addresses, government IDs, or medical record numbers.

## 2. Indian Digital Personal Data Protection (DPDP) Alignment
NEUROTRACE X incorporates core principles aligned with India's **Digital Personal Data Protection Act (DPDP Act, 2023)**:
1. **Explicit, Notice-Driven Consent:** `consent_records` tracks explicit consent (`accepted`), purpose scope (`non_clinical_biomedical_research_screening`), DPDP notice acknowledgment (`dpdp_notice_acknowledged`), and consent timestamps/revocations via `/api/v1/consent`.
2. **Purpose Limitation:** Stored derived features are scoped strictly to non-clinical screening research and longitudinal self-comparison.
3. **Right to Erasure:** Participants can delete individual assessments (`DELETE /api/v1/assessments/{id}`) or erase their entire profile, consents, results, and history via `DELETE /api/v1/users/{subject_code}/data` (enforced via SQL `ON DELETE CASCADE`).
4. **Data Portability:** Assessment records can be exported as structured JSON (`/export`) or portable PDF reports (`/report`).

## 3. Application Security Controls
- **Path Traversal Prevention:** Upload filenames are rejected (`400 Bad Request`) if they contain directory separators, `..`, or null bytes; `subject_code` enforces `^[A-Za-z0-9_-]{2,48}$`.
- **File Type & Size Enforcement:** Strict extension whitelists (`415 Unsupported Media Type`), 0-byte empty upload rejection (`400`), and incremental chunked reads capped at `MAX_UPLOAD_MB` (`413 Payload Too Large`).
- **Sanitized Error Responses:** A global FastAPI exception handler logs exceptions internally while returning generic client messages so internal file paths, SQL statements, or stack traces are never exposed.
- **Secrets Hygiene:** `.env` files are excluded in `.gitignore`, and `.env.example` holds placeholder defaults only.
