"""Integration tests for ISO20022MessageLoader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from langchain_core.documents import Document

from langchain_fsi.document_loaders.iso20022 import ISO20022MessageLoader


# Realistic multi-transaction pain.001 message
REALISTIC_PAIN_001 = """<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pain.001.001.03">
  <CstmrCdtTrfInitn>
    <GrpHdr>
      <MsgId>PAYROLL-2024-01-15</MsgId>
      <CreDtTm>2024-01-15T08:00:00</CreDtTm>
      <NbOfTxs>3</NbOfTxs>
      <CtrlSum>185000.00</CtrlSum>
      <InitgPty>
        <Nm>ACME Financial Services Inc.</Nm>
      </InitgPty>
    </GrpHdr>
    <PmtInf>
      <PmtInfId>PAYROLL-BATCH-001</PmtInfId>
      <PmtMtd>TRF</PmtMtd>
      <ReqdExctnDt>2024-01-16</ReqdExctnDt>
      <Dbtr>
        <Nm>ACME Financial Services Inc.</Nm>
      </Dbtr>
      <CdtTrfTxInf>
        <PmtId>
          <EndToEndId>SAL-001-2024</EndToEndId>
        </PmtId>
        <Amt>
          <InstdAmt Ccy="USD">75000.00</InstdAmt>
        </Amt>
        <Cdtr>
          <Nm>John Smith</Nm>
        </Cdtr>
        <RmtInf>
          <Ustrd>January 2024 Salary - VP Engineering</Ustrd>
        </RmtInf>
      </CdtTrfTxInf>
      <CdtTrfTxInf>
        <PmtId>
          <EndToEndId>SAL-002-2024</EndToEndId>
        </PmtId>
        <Amt>
          <InstdAmt Ccy="USD">60000.00</InstdAmt>
        </Amt>
        <Cdtr>
          <Nm>Jane Doe</Nm>
        </Cdtr>
        <RmtInf>
          <Ustrd>January 2024 Salary - Director of Compliance</Ustrd>
        </RmtInf>
      </CdtTrfTxInf>
      <CdtTrfTxInf>
        <PmtId>
          <EndToEndId>SAL-003-2024</EndToEndId>
        </PmtId>
        <Amt>
          <InstdAmt Ccy="USD">50000.00</InstdAmt>
        </Amt>
        <Cdtr>
          <Nm>Bob Johnson</Nm>
        </Cdtr>
        <RmtInf>
          <Ustrd>January 2024 Salary - Senior Analyst</Ustrd>
        </RmtInf>
      </CdtTrfTxInf>
    </PmtInf>
  </CstmrCdtTrfInitn>
</Document>
"""


@pytest.mark.integration
class TestISO20022Integration:
    """Integration tests simulating full ISO 20022 processing workflows."""

    def test_end_to_end_pain001_per_transaction(self, tmp_path):
        xml_file = tmp_path / "payroll.xml"
        xml_file.write_text(REALISTIC_PAIN_001)

        loader = ISO20022MessageLoader(
            file_path=str(xml_file),
            extract_transactions=True,
        )
        docs = loader.load()

        assert len(docs) == 3

        # Check all are proper Documents
        for doc in docs:
            assert isinstance(doc, Document)
            assert doc.metadata["document_type"] == "iso20022"
            assert doc.metadata["message_type"] == "pain.001"
            assert doc.metadata["message_id"] == "PAYROLL-2024-01-15"

        # Check first transaction
        assert "75000.00" in docs[0].page_content
        assert docs[0].metadata["currency"] == "USD"
        assert docs[0].metadata["end_to_end_id"] == "SAL-001-2024"

        # Check creditor names
        creditors = [d.metadata["creditor_name"] for d in docs]
        assert "John Smith" in creditors
        assert "Jane Doe" in creditors
        assert "Bob Johnson" in creditors

    def test_end_to_end_pain001_single_document(self, tmp_path):
        xml_file = tmp_path / "payroll.xml"
        xml_file.write_text(REALISTIC_PAIN_001)

        loader = ISO20022MessageLoader(
            file_path=str(xml_file),
            extract_transactions=False,
        )
        docs = loader.load()

        assert len(docs) == 1
        content = docs[0].page_content
        assert "John Smith" in content
        assert "Jane Doe" in content
        assert "Bob Johnson" in content
        assert docs[0].metadata["transaction_count"] == 3

    def test_multiple_file_processing(self, tmp_path):
        f1 = tmp_path / "payroll.xml"
        f1.write_text(REALISTIC_PAIN_001)
        f2 = tmp_path / "payroll_copy.xml"
        f2.write_text(REALISTIC_PAIN_001)

        loader = ISO20022MessageLoader(
            file_paths=[str(f1), str(f2)],
            extract_transactions=False,
        )
        docs = loader.load()
        assert len(docs) == 2

    def test_metadata_completeness(self, tmp_path):
        xml_file = tmp_path / "payroll.xml"
        xml_file.write_text(REALISTIC_PAIN_001)

        loader = ISO20022MessageLoader(
            file_path=str(xml_file),
            extract_transactions=True,
        )
        docs = loader.load()

        meta = docs[0].metadata
        expected_keys = [
            "source", "document_type", "message_type", "message_type_name",
            "message_id", "creation_date", "number_of_transactions",
            "transaction_index", "end_to_end_id", "amount", "currency",
            "creditor_name",
        ]
        for key in expected_keys:
            assert key in meta, f"Missing metadata key: {key}"

    def test_raw_xml_inclusion(self, tmp_path):
        xml_file = tmp_path / "payroll.xml"
        xml_file.write_text(REALISTIC_PAIN_001)

        loader = ISO20022MessageLoader(
            file_path=str(xml_file),
            extract_transactions=True,
            include_raw_xml=True,
        )
        docs = loader.load()

        for doc in docs:
            assert "raw_xml" in doc.metadata
            assert "<" in doc.metadata["raw_xml"]
