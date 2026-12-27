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
    assert "Resume text not detected" in page
