"""MCP server tools read the real knowledge base, public level only."""

from app import mcp_server


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def count(self):
        return len(self.rows)

    def query(self, query_texts, n_results, where, include):
        # Deliberately ignore the where filter: the server must
        # re-check metadata itself and drop non-public rows.
        rows = self.rows[:n_results]
        return {
            "documents": [[row["text"] for row in rows]],
            "metadatas": [
                [
                    {"title": row["title"], "permission": row["permission"]}
                    for row in rows
                ]
            ],
            "distances": [[0.1 for _ in rows]],
        }

    def get(self, include):
        return {
            "metadatas": [
                {"title": row["title"], "permission": row["permission"]}
                for row in self.rows
            ]
        }


ROWS = [
    {"title": "公司简介", "permission": "public", "text": "本公司成立于2015年，总部位于上海。"},
    {"title": "财务发票管理", "permission": "finance", "text": "发票必须在30天内提交。"},
]


def _install(monkeypatch):
    monkeypatch.setattr(mcp_server, "_collection", FakeCollection(ROWS))


def test_search_only_returns_public_documents(monkeypatch):
    _install(monkeypatch)
    result = mcp_server.search_company_knowledge("公司成立于哪年")
    assert "公司简介" in result
    assert "财务发票管理" not in result
    assert "发票" not in result


def test_get_company_info_uses_knowledge_base(monkeypatch):
    _install(monkeypatch)
    assert "2015" in mcp_server.get_company_info("本公司")
    assert "No information found" in mcp_server.get_company_info("不存在的公司XYZ")


def test_stats_counts_by_permission_without_content(monkeypatch):
    _install(monkeypatch)
    result = mcp_server.get_knowledge_base_stats()
    assert "public: 1" in result
    assert "finance: 1" in result
    assert "发票" not in result
