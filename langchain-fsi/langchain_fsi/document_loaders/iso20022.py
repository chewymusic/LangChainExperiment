"""ISO 20022 XML payment message loader for LangChain.

Parses ISO 20022 XML messages (pain.001, pacs.008, camt.053) into
LangChain Document objects with structured payment details extraction.

Example:
    .. code-block:: python

        from langchain_fsi import ISO20022MessageLoader

        loader = ISO20022MessageLoader(
            file_path="payment_instruction.xml",
        )
        docs = loader.load()
        print(docs[0].metadata["message_type"])
        print(docs[0].metadata["total_amount"])
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional
from xml.etree import ElementTree as ET

from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Common ISO 20022 message type mappings
MESSAGE_TYPE_MAP = {
    "pain.001": "CustomerCreditTransferInitiation",
    "pain.002": "CustomerPaymentStatusReport",
    "pain.008": "CustomerDirectDebitInitiation",
    "pacs.002": "FIToFIPaymentStatusReport",
    "pacs.003": "FIToFICustomerDirectDebit",
    "pacs.004": "PaymentReturn",
    "pacs.008": "FIToFICustomerCreditTransfer",
    "pacs.009": "FinancialInstitutionCreditTransfer",
    "camt.052": "BankToCustomerAccountReport",
    "camt.053": "BankToCustomerStatement",
    "camt.054": "BankToCustomerDebitCreditNotification",
}

AMOUNT_TAGS = {"InstdAmt", "IntrBkSttlmAmt", "TtlIntrBkSttlmAmt", "Amt", "TxAmt"}
CURRENCY_ATTR = "Ccy"


class PaymentDetail(BaseModel):
    """Structured details of a single payment transaction."""

    transaction_id: str = Field(default="", description="Unique transaction identifier.")
    end_to_end_id: str = Field(default="", description="End-to-end payment reference.")
    amount: str = Field(default="", description="Transaction amount.")
    currency: str = Field(default="", description="Currency code (ISO 4217).")
    debtor_name: str = Field(default="", description="Name of the debtor/payer.")
    debtor_account: str = Field(default="", description="Debtor account identifier.")
    debtor_agent_bic: str = Field(default="", description="Debtor agent BIC code.")
    creditor_name: str = Field(default="", description="Name of the creditor/payee.")
    creditor_account: str = Field(default="", description="Creditor account identifier.")
    creditor_agent_bic: str = Field(default="", description="Creditor agent BIC code.")
    remittance_info: str = Field(default="", description="Payment remittance information.")
    status: str = Field(default="", description="Transaction status if available.")


class ISO20022MessageLoader(BaseLoader):
    """Load and parse ISO 20022 XML payment messages.

    Supports the most common ISO 20022 message types used in banking:
    - pain.001 (Customer Credit Transfer Initiation)
    - pacs.008 (FI to FI Customer Credit Transfer)
    - camt.053 (Bank to Customer Statement)
    And other standard message types.

    Args:
        file_path: Path to an ISO 20022 XML file.
        file_paths: List of paths to ISO 20022 XML files.
        xml_content: Raw XML string to parse directly.
        extract_transactions: If True, create one Document per transaction.
        include_raw_xml: Whether to include raw XML snippets in metadata.

    Raises:
        ValueError: If none of file_path, file_paths, or xml_content is provided.

    Example:
        .. code-block:: python

            loader = ISO20022MessageLoader(file_path="pain001.xml")
            docs = loader.load()
    """

    def __init__(
        self,
        *,
        file_path: Optional[str] = None,
        file_paths: Optional[List[str]] = None,
        xml_content: Optional[str] = None,
        extract_transactions: bool = True,
        include_raw_xml: bool = False,
    ) -> None:
        if not any([file_path, file_paths, xml_content]):
            raise ValueError(
                "At least one of 'file_path', 'file_paths', or 'xml_content' "
                "must be provided."
            )
        self.file_path = file_path
        self.file_paths = file_paths
        self.xml_content = xml_content
        self.extract_transactions = extract_transactions
        self.include_raw_xml = include_raw_xml

    @staticmethod
    def _detect_namespace(root: ET.Element) -> str:
        """Detect the ISO 20022 namespace from the root element."""
        tag = root.tag
        match = re.match(r"\{(.+)\}", tag)
        return match.group(1) if match else ""

    @staticmethod
    def _detect_message_type(namespace: str) -> str:
        """Extract the message type code from the namespace URI."""
        match = re.search(r"xsd:([a-z]+\.\d+)", namespace)
        return match.group(1) if match else "unknown"

    def _find_element(self, parent: ET.Element, ns: str, *tags: str) -> Optional[ET.Element]:
        """Find first matching element by trying multiple tag names."""
        for tag in tags:
            el = parent.find(f".//{{{ns}}}{tag}") if ns else parent.find(f".//{tag}")
            if el is not None:
                return el
        return None

    def _find_all(self, parent: ET.Element, ns: str, tag: str) -> List[ET.Element]:
        """Find all matching elements."""
        if ns:
            return parent.findall(f".//{{{ns}}}{tag}")
        return parent.findall(f".//{tag}")

    def _get_text(self, parent: ET.Element, ns: str, *tags: str) -> str:
        """Get text content from first matching element."""
        el = self._find_element(parent, ns, *tags)
        return el.text.strip() if el is not None and el.text else ""

    def _parse_party(self, parent: ET.Element, ns: str, party_tag: str) -> Dict[str, str]:
        """Parse a party element (Dbtr, Cdtr, etc.) into structured data."""
        party_el = self._find_element(parent, ns, party_tag)
        if party_el is None:
            return {"name": "", "account": "", "bic": ""}

        name = self._get_text(party_el, ns, "Nm")
        account = self._get_text(party_el, ns, "IBAN", "Id", "Othr")
        bic = self._get_text(parent, ns, "BICFI", "BIC")

        return {"name": name, "account": account, "bic": bic}

    def _parse_transaction(self, tx_el: ET.Element, ns: str) -> PaymentDetail:
        """Parse a single transaction element."""
        tx_id = self._get_text(tx_el, ns, "TxId", "InstrId", "MsgId")
        e2e_id = self._get_text(tx_el, ns, "EndToEndId")

        amount_el = None
        for tag in AMOUNT_TAGS:
            amount_el = self._find_element(tx_el, ns, tag)
            if amount_el is not None:
                break

        amount = amount_el.text.strip() if amount_el is not None and amount_el.text else ""
        currency = amount_el.get(CURRENCY_ATTR, "") if amount_el is not None else ""

        debtor = self._parse_party(tx_el, ns, "Dbtr")
        creditor = self._parse_party(tx_el, ns, "Cdtr")
        remittance = self._get_text(tx_el, ns, "Ustrd", "Strd", "RmtInf")
        status = self._get_text(tx_el, ns, "TxSts", "StsRsnInf")

        return PaymentDetail(
            transaction_id=tx_id,
            end_to_end_id=e2e_id,
            amount=amount,
            currency=currency,
            debtor_name=debtor["name"],
            debtor_account=debtor["account"],
            debtor_agent_bic=debtor["bic"],
            creditor_name=creditor["name"],
            creditor_account=creditor["account"],
            creditor_agent_bic=creditor["bic"],
            remittance_info=remittance,
            status=status,
        )

    def _parse_xml(self, xml_str: str, source: str = "") -> List[Document]:
        """Parse an ISO 20022 XML string into Documents."""
        root = ET.fromstring(xml_str)
        ns = self._detect_namespace(root)
        msg_type = self._detect_message_type(ns)
        msg_type_name = MESSAGE_TYPE_MAP.get(msg_type, msg_type)

        creation_date = self._get_text(root, ns, "CreDtTm")
        msg_id = self._get_text(root, ns, "MsgId")
        num_txs = self._get_text(root, ns, "NbOfTxs")
        ctrl_sum = self._get_text(root, ns, "CtrlSum")
        initiating_party = self._get_text(root, ns, "InitgPty", "Nm")

        base_metadata: Dict[str, Any] = {
            "source": source,
            "document_type": "iso20022",
            "message_type": msg_type,
            "message_type_name": msg_type_name,
            "message_id": msg_id,
            "creation_date": creation_date,
            "number_of_transactions": num_txs,
            "control_sum": ctrl_sum,
            "initiating_party": initiating_party,
            "namespace": ns,
        }

        tx_tags = [
            "CdtTrfTxInf", "DrctDbtTxInf", "TxDtls", "Ntry",
            "FIToFICstmrCdtTrf", "Stmt", "Rpt",
        ]
        transactions: List[ET.Element] = []
        for tag in tx_tags:
            found = self._find_all(root, ns, tag)
            if found:
                transactions = found
                break

        if not transactions:
            content_parts = [
                f"ISO 20022 Message: {msg_type_name} ({msg_type})",
                f"Message ID: {msg_id}",
                f"Created: {creation_date}",
                f"Transactions: {num_txs}",
            ]
            if ctrl_sum:
                content_parts.append(f"Control Sum: {ctrl_sum}")
            content_parts.append(f"\nRaw content:\n{xml_str[:5000]}")

            return [Document(page_content="\n".join(content_parts), metadata=base_metadata)]

        if not self.extract_transactions:
            details = [self._parse_transaction(tx_el, ns) for tx_el in transactions]
            content = self._format_message_summary(
                msg_type, msg_type_name, msg_id, creation_date, details
            )
            base_metadata["transaction_count"] = len(details)
            total = sum(float(d.amount) for d in details if d.amount)
            if total:
                currencies = {d.currency for d in details if d.currency}
                base_metadata["total_amount"] = f"{total:.2f}"
                base_metadata["currencies"] = list(currencies)

            return [Document(page_content=content, metadata=base_metadata)]

        docs: List[Document] = []
        for i, tx_el in enumerate(transactions):
            detail = self._parse_transaction(tx_el, ns)
            content = self._format_transaction(detail, i + 1, len(transactions))
            tx_metadata = {**base_metadata, **detail.model_dump(), "transaction_index": i}
            if self.include_raw_xml:
                tx_metadata["raw_xml"] = ET.tostring(tx_el, encoding="unicode")
            docs.append(Document(page_content=content, metadata=tx_metadata))

        return docs

    @staticmethod
    def _format_message_summary(
        msg_type: str, msg_type_name: str, msg_id: str,
        creation_date: str, details: List[PaymentDetail],
    ) -> str:
        """Format a complete message summary."""
        lines = [
            f"ISO 20022 {msg_type_name} ({msg_type})",
            f"Message ID: {msg_id}",
            f"Created: {creation_date}",
            f"Total Transactions: {len(details)}",
            "",
        ]
        for i, d in enumerate(details, 1):
            lines.append(f"--- Transaction {i} ---")
            if d.transaction_id:
                lines.append(f"  ID: {d.transaction_id}")
            if d.amount:
                lines.append(f"  Amount: {d.amount} {d.currency}")
            if d.debtor_name:
                lines.append(f"  Debtor: {d.debtor_name}")
            if d.creditor_name:
                lines.append(f"  Creditor: {d.creditor_name}")
            if d.remittance_info:
                lines.append(f"  Remittance: {d.remittance_info}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _format_transaction(detail: PaymentDetail, index: int, total: int) -> str:
        """Format a single transaction as readable text."""
        lines = [f"Payment Transaction {index}/{total}"]
        if detail.transaction_id:
            lines.append(f"Transaction ID: {detail.transaction_id}")
        if detail.end_to_end_id:
            lines.append(f"End-to-End ID: {detail.end_to_end_id}")
        if detail.amount:
            lines.append(f"Amount: {detail.amount} {detail.currency}")
        if detail.debtor_name:
            lines.append(f"Debtor: {detail.debtor_name}")
        if detail.debtor_account:
            lines.append(f"Debtor Account: {detail.debtor_account}")
        if detail.debtor_agent_bic:
            lines.append(f"Debtor BIC: {detail.debtor_agent_bic}")
        if detail.creditor_name:
            lines.append(f"Creditor: {detail.creditor_name}")
        if detail.creditor_account:
            lines.append(f"Creditor Account: {detail.creditor_account}")
        if detail.creditor_agent_bic:
            lines.append(f"Creditor BIC: {detail.creditor_agent_bic}")
        if detail.remittance_info:
            lines.append(f"Remittance Info: {detail.remittance_info}")
        if detail.status:
            lines.append(f"Status: {detail.status}")
        return "\n".join(lines)

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load ISO 20022 messages.

        Yields:
            Document objects with parsed payment data.
        """
        sources: List[tuple] = []

        if self.xml_content:
            sources.append((self.xml_content, "xml_content"))

        if self.file_path:
            path = Path(self.file_path)
            try:
                sources.append((path.read_text(encoding="utf-8"), str(path)))
            except FileNotFoundError:
                raise FileNotFoundError(f"File not found: {self.file_path}")

        if self.file_paths:
            for fp in self.file_paths:
                path = Path(fp)
                try:
                    sources.append((path.read_text(encoding="utf-8"), str(path)))
                except FileNotFoundError:
                    logger.warning("File not found, skipping: %s", fp)

        for xml_str, source in sources:
            try:
                docs = self._parse_xml(xml_str, source)
                yield from docs
            except ET.ParseError as e:
                logger.error("XML parse error for %s: %s", source, e)
            except Exception as e:
                logger.error("Error processing %s: %s", source, e)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async lazy load — delegates to sync since file I/O is local."""
        for doc in self.lazy_load():
            yield doc
