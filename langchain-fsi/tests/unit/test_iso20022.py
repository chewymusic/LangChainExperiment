"""Unit tests for ISO20022MessageLoader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from langchain_core.documents import Document

from langchain_fsi.document_loaders.iso20022 import (
    ISO20022MessageLoader,
    PaymentDetail,
    MESSAGE_TYPE_MAP,
)


# ------------------------------------------------------------------
# Sample XML messages
# ------------------------------------------------------------------

PAIN_001_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pain.001.001.03">
  <CstmrCdtTrfInitn>
    <GrpHdr>
      <MsgId>MSG-001-2024</MsgId>
      <CreDtTm>2024-01-15T10:30:00</CreDtTm>
      <NbOfTxs>2</NbOfTxs>
      <CtrlSum>15000.00</CtrlSum>
      <InitgPty>
        <Nm>ACME Corporation</Nm>
      </InitgPty>
    </GrpHdr>
    <PmtInf>
      <PmtInfId>PMT-001</PmtInfId>
      <CdtTrfTxInf>
        <PmtId>
          <EndToEndId>E2E-001</EndToEndId>
        </PmtId>
        <Amt>
          <InstdAmt Ccy="USD">10000.00</InstdAmt>
        </Amt>
        <Dbtr>
          <Nm>ACME Corporation</Nm>
        </Dbtr>
        <Cdtr>
          <Nm>Supplier Co.</Nm>
        </Cdtr>
        <RmtInf>
          <Ustrd>Invoice INV-2024-001</Ustrd>
        </RmtInf>
      </CdtTrfTxInf>
      <CdtTrfTxInf>
        <PmtId>
          <EndToEndId>E2E-002</EndToEndId>
        </PmtId>
        <Amt>
          <InstdAmt Ccy="USD">5000.00</InstdAmt>
        </Amt>
        <Dbtr>
          <Nm>ACME Corporation</Nm>
        </Dbtr>
        <Cdtr>
          <Nm>Service Provider LLC</Nm>
        </Cdtr>
        <RmtInf>
          <Ustrd>Invoice INV-2024-002</Ustrd>
        </RmtInf>
      </CdtTrfTxInf>
    </PmtInf>
  </CstmrCdtTrfInitn>
</Document>
"""

PACS_008_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:pacs.008.001.02">
  <FIToFICstmrCdtTrf>
    <GrpHdr>
      <MsgId>PACS-001-2024</MsgId>
      <CreDtTm>2024-01-15T14:00:00</CreDtTm>
      <NbOfTxs>1</NbOfTxs>
    </GrpHdr>
    <CdtTrfTxInf>
      <PmtId>
        <TxId>TXN-001</TxId>
        <EndToEndId>E2E-PACS-001</EndToEndId>
      </PmtId>
      <IntrBkSttlmAmt Ccy="EUR">25000.00</IntrBkSttlmAmt>
      <Dbtr>
        <Nm>European Company GmbH</Nm>
      </Dbtr>
      <Cdtr>
        <Nm>UK Trading Ltd</Nm>
      </Cdtr>
    </CdtTrfTxInf>
  </FIToFICstmrCdtTrf>
</Document>
"""

CAMT_053_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document xmlns="urn:iso:std:iso:20022:tech:xsd:camt.053.001.02">
  <BkToCstmrStmt>
    <GrpHdr>
      <MsgId>CAMT-053-001</MsgId>
      <CreDtTm>2024-01-16T06:00:00</CreDtTm>
    </GrpHdr>
    <Stmt>
      <Id>STMT-001</Id>
      <Ntry>
        <Amt Ccy="USD">1500.00</Amt>
        <NtryDtls>
          <TxDtls>
            <RmtInf>
              <Ustrd>Payment for services rendered</Ustrd>
            </RmtInf>
          </TxDtls>
        </NtryDtls>
      </Ntry>
    </Stmt>
  </BkToCstmrStmt>
</Document>
"""


# ------------------------------------------------------------------
# Validation tests
# ------------------------------------------------------------------

class TestISO20022Validation:
    def test_requires_input(self):
        with pytest.raises(ValueError, match="At least one"):
            ISO20022MessageLoader()

    def test_accepts_xml_content(self):
        loader = ISO20022MessageLoader(xml_content=PAIN_001_XML)
        assert loader.xml_content is not None

    def test_accepts_file_path(self, tmp_path):
        xml_file = tmp_path / "test.xml"
        xml_file.write_text(PAIN_001_XML)
        loader = ISO20022MessageLoader(file_path=str(xml_file))
        assert loader.file_path is not None


# ------------------------------------------------------------------
# Namespace detection tests
# ------------------------------------------------------------------

class TestNamespaceDetection:
    def test_detect_pain_001(self):
        loader = ISO20022MessageLoader(xml_content=PAIN_001_XML)
        from xml.etree import ElementTree as ET
        root = ET.fromstring(PAIN_001_XML)
        ns = loader._detect_namespace(root)
        assert "pain.001" in ns

    def test_detect_pacs_008(self):
        loader = ISO20022MessageLoader(xml_content=PACS_008_XML)
        from xml.etree import ElementTree as ET
        root = ET.fromstring(PACS_008_XML)
        msg_type = loader._detect_message_type(loader._detect_namespace(root))
        assert msg_type == "pacs.008"

    def test_detect_camt_053(self):
        loader = ISO20022MessageLoader(xml_content=CAMT_053_XML)
        from xml.etree import ElementTree as ET
        root = ET.fromstring(CAMT_053_XML)
        msg_type = loader._detect_message_type(loader._detect_namespace(root))
        assert msg_type == "camt.053"


# ------------------------------------------------------------------
# Parsing tests
# ------------------------------------------------------------------

class TestParsing:
    def test_parse_pain_001_transactions(self):
        loader = ISO20022MessageLoader(
            xml_content=PAIN_001_XML,
            extract_transactions=True,
        )
        docs = list(loader.lazy_load())
        assert len(docs) == 2
        assert docs[0].metadata["message_type"] == "pain.001"
        assert docs[0].metadata["message_id"] == "MSG-001-2024"
        assert docs[0].metadata["currency"] == "USD"

    def test_parse_pain_001_single_document(self):
        loader = ISO20022MessageLoader(
            xml_content=PAIN_001_XML,
            extract_transactions=False,
        )
        docs = list(loader.lazy_load())
        assert len(docs) == 1
        assert "ACME Corporation" in docs[0].page_content
        assert docs[0].metadata["message_type"] == "pain.001"

    def test_parse_pacs_008(self):
        loader = ISO20022MessageLoader(
            xml_content=PACS_008_XML,
            extract_transactions=True,
        )
        docs = list(loader.lazy_load())
        assert len(docs) >= 1
        assert docs[0].metadata["message_type"] == "pacs.008"
        assert "EUR" in docs[0].page_content or docs[0].metadata.get("currency") == "EUR"

    def test_parse_camt_053(self):
        loader = ISO20022MessageLoader(
            xml_content=CAMT_053_XML,
            extract_transactions=True,
        )
        docs = list(loader.lazy_load())
        assert len(docs) >= 1
        assert docs[0].metadata["message_type"] == "camt.053"

    def test_metadata_includes_required_fields(self):
        loader = ISO20022MessageLoader(xml_content=PAIN_001_XML)
        docs = list(loader.lazy_load())
        meta = docs[0].metadata
        assert "message_type" in meta
        assert "message_id" in meta
        assert "creation_date" in meta
        assert "document_type" in meta
        assert meta["document_type"] == "iso20022"


# ------------------------------------------------------------------
# File loading tests
# ------------------------------------------------------------------

class TestFileLoading:
    def test_load_from_file(self, tmp_path):
        xml_file = tmp_path / "pain001.xml"
        xml_file.write_text(PAIN_001_XML)

        loader = ISO20022MessageLoader(file_path=str(xml_file))
        docs = list(loader.lazy_load())
        assert len(docs) >= 1
        assert docs[0].metadata["source"] == str(xml_file)

    def test_load_from_multiple_files(self, tmp_path):
        f1 = tmp_path / "pain001.xml"
        f1.write_text(PAIN_001_XML)
        f2 = tmp_path / "pacs008.xml"
        f2.write_text(PACS_008_XML)

        loader = ISO20022MessageLoader(file_paths=[str(f1), str(f2)])
        docs = list(loader.lazy_load())
        msg_types = {d.metadata["message_type"] for d in docs}
        assert "pain.001" in msg_types
        assert "pacs.008" in msg_types

    def test_load_missing_file(self):
        loader = ISO20022MessageLoader(file_path="/nonexistent/file.xml")
        with pytest.raises(FileNotFoundError):
            list(loader.lazy_load())

    def test_invalid_xml(self):
        loader = ISO20022MessageLoader(xml_content="<not valid xml")
        docs = list(loader.lazy_load())
        assert len(docs) == 0  # Error logged, no documents produced


# ------------------------------------------------------------------
# Model tests
# ------------------------------------------------------------------

class TestPaymentDetail:
    def test_payment_detail_creation(self):
        detail = PaymentDetail(
            transaction_id="TXN-001",
            amount="10000.00",
            currency="USD",
            debtor_name="ACME Corp",
            creditor_name="Vendor Inc",
        )
        assert detail.transaction_id == "TXN-001"
        assert detail.amount == "10000.00"
        d = detail.model_dump()
        assert "debtor_name" in d

    def test_message_type_map(self):
        assert "pain.001" in MESSAGE_TYPE_MAP
        assert "pacs.008" in MESSAGE_TYPE_MAP
        assert "camt.053" in MESSAGE_TYPE_MAP
