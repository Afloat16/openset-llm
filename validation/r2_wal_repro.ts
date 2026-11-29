import assert from "node:assert/strict";
import { mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { runStorageRepairCommand } from "../src/storage-backup-repair.js";

const dir = mkdtempSync(join(tmpdir(), "bili-native-wal-repro-"));
const from = join(dir, "source.db");
const source = new DatabaseSync(from);
try {
    source.exec("PRAGMA journal_mode=WAL; CREATE TABLE sessions (session_id TEXT PRIMARY KEY); INSERT INTO sessions VALUES ('checkpointed'); PRAGMA wal_checkpoint(TRUNCATE);");
    source.exec("INSERT INTO sessions VALUES ('committed-in-wal');");
    writeFileSync(join(dir, "index.db"), "corrupt target database");
    const sourceRows = source.prepare("SELECT * FROM sessions ORDER BY session_id").all();
    const walBytes = statSync(`${from}-wal`).size;
    const result = await runStorageRepairCommand({ dir, from, json: true });
    const restored = new DatabaseSync(join(dir, "index.db"), { readOnly: true });
    try {
        const restoredRows = restored.prepare("SELECT * FROM sessions ORDER BY session_id").all();
        console.log(JSON.stringify({ sourceRows, walBytes, result, restoredRows }, null, 2));
        assert.equal(result.code, 0);
        assert.deepEqual(restoredRows, sourceRows, "repair must preserve every committed row it verified");
    } finally {
        restored.close();
    }
} finally {
    source.close();
    rmSync(dir, { recursive: true, force: true });
}
