from __future__ import annotations

from typing import Optional
import lancedb
from lancedb.table import Table

from mosaic.config import settings
from mosaic.models import Chunk, QueryResult, make_lance_schema


class MosaicDB:
    def __init__(self):
        settings.ensure_dirs()
        self._db = lancedb.connect(str(settings.db_path))

    def _table(self, collection: str) -> Table:
        if collection in self._db.table_names():
            return self._db.open_table(collection)
        return self._db.create_table(
            collection,
            schema=make_lance_schema(settings.embed_dimensions),
        )

    def upsert(self, chunk: Chunk) -> None:
        table = self._table(chunk.collection)
        row = chunk.model_dump()
        # LanceDB upsert: merge on id
        table.merge_insert("id") \
            .when_matched_update_all() \
            .when_not_matched_insert_all() \
            .execute([row])

    def upsert_batch(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        collection = chunks[0].collection
        table = self._table(collection)
        rows = [c.model_dump() for c in chunks]
        table.merge_insert("id") \
            .when_matched_update_all() \
            .when_not_matched_insert_all() \
            .execute(rows)

    def exists(self, chunk_id: str, collection: str) -> bool:
        if collection not in self._db.table_names():
            return False
        table = self._db.open_table(collection)
        results = table.search().where(f"id = '{chunk_id}'").limit(1).to_list()
        return len(results) > 0

    def source_exists(self, source: str, collection: str) -> bool:
        if collection not in self._db.table_names():
            return False
        table = self._db.open_table(collection)
        safe_source = source.replace("'", "''")
        results = table.search().where(f"source = '{safe_source}'").limit(1).to_list()
        return len(results) > 0

    def query(
        self,
        embedding: list[float],
        collection: str,
        top_k: int = 5,
        media_type: Optional[str] = None,
    ) -> list[QueryResult]:
        if collection not in self._db.table_names():
            return []
        table = self._db.open_table(collection)
        search = table.search(embedding, vector_column_name="embedding").limit(top_k * 3)
        if media_type:
            search = search.where(f"media_type = '{media_type}'")

        rows = search.to_list()
        results = []
        for row in rows:
            distance = row.get("_distance", 1.0)
            similarity = max(0.0, 1.0 - distance)
            results.append(QueryResult(
                content=row["content"],
                similarity=round(similarity, 4),
                source=row["source"],
                media_type=row["media_type"],
                chunk_index=row["chunk_index"],
                total_chunks=row["total_chunks"],
                time_start=row.get("time_start"),
                time_end=row.get("time_end"),
                page_number=row.get("page_number"),
                chunk_path=row.get("chunk_path"),
            ))
        return results

    def delete_source(self, source: str, collection: str) -> int:
        if collection not in self._db.table_names():
            return 0
        table = self._db.open_table(collection)
        safe_source = source.replace("'", "''")
        before = table.count_rows()
        table.delete(f"source = '{safe_source}'")
        return before - table.count_rows()

    def list_sources(self, collection: str) -> list[dict]:
        if collection not in self._db.table_names():
            return []
        table = self._db.open_table(collection)
        rows = table.search().select(["source", "media_type", "total_chunks", "ingested_at"]).to_list()
        seen: dict[str, dict] = {}
        for row in rows:
            src = row["source"]
            if src not in seen:
                seen[src] = {
                    "source": src,
                    "media_type": row["media_type"],
                    "chunks": row["total_chunks"],
                    "ingested_at": row["ingested_at"],
                }
        return sorted(seen.values(), key=lambda x: x["ingested_at"], reverse=True)

    def collection_stats(self, collection: str) -> dict:
        if collection not in self._db.table_names():
            return {"collection": collection, "chunks": 0, "sources": 0}
        table = self._db.open_table(collection)
        total = table.count_rows()
        rows = table.search().select(["source"]).to_list()
        unique_sources = len({r["source"] for r in rows})
        return {"collection": collection, "chunks": total, "sources": unique_sources}

    def list_collections(self) -> list[str]:
        return self._db.table_names()

    def drop_collection(self, collection: str) -> None:
        if collection in self._db.table_names():
            self._db.drop_table(collection)

    def ensure_indexes(self, collection: str) -> None:
        """Create vector + FTS indexes for fast hybrid search."""
        if collection not in self._db.table_names():
            return
        table = self._db.open_table(collection)
        if table.count_rows() < 256:
            return  # not enough rows to benefit from ANN index
        try:
            table.create_index("embedding")
        except Exception:
            pass
        try:
            table.create_fts_index("content", replace=True)
        except Exception:
            pass
