import io

import app as resume_app

client = resume_app.app.test_client()
RESUME = "Java developer with Spring, Hibernate, J2EE, JSP and servlets. Built web services in Java."


def test_text_resume_gets_a_category():
    page = client.post("/", data={"resume": RESUME}).get_data(as_text=True)
    assert "Java Developer" in page


def test_pdf_field_in_the_form_is_the_one_the_app_reads(monkeypatch):
    assert 'name="resume_file"' in client.get("/").get_data(as_text=True)
    monkeypatch.setattr(resume_app, "extract_text_from_pdf", lambda file: RESUME)
    page = client.post("/", data={"resume_file": (io.BytesIO(b"pdf"), "cv.pdf")}).get_data(as_text=True)
    assert "Java Developer" in page


def test_empty_input_is_handled():
    page = client.post("/", data={"resume": ""}).get_data(as_text=True)
    assert "Paste your resume or upload a PDF first" in page


def make_pdf(text):
    """Build a tiny one-page PDF, so the test goes through the real PDF reader."""
    stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 900 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = b"%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n%s\nendobj\n" % (number, content)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return body + b"xref\n0 6\n0000000000 65535 f \n%strailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (
        table,
        len(body),
    )


def upload(data):
    return client.post("/", data={"resume_file": (io.BytesIO(data), "cv.pdf")})


def test_real_pdf_is_read():
    assert "Best match: Java Developer" in upload(make_pdf(RESUME)).get_data(as_text=True)


def test_unreadable_pdf_gets_a_clear_message():
    assert "No text found in this PDF" in upload(b"not a pdf").get_data(as_text=True)


def test_too_big_file_gets_a_clear_message():
    response = upload(b"0" * (6 * 1024 * 1024))
    assert response.status_code == 413
    assert "The limit is 5 MB" in response.get_data(as_text=True)


def test_three_matches_best_first():
    scores = [confidence for _, confidence in resume_app.predict(RESUME)]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)


def test_text_that_is_not_a_resume_is_marked_unsure():
    page = client.post("/", data={"resume": "I like cooking pasta and long walks on the beach"})
    assert "Not sure about this one" in page.get_data(as_text=True)
