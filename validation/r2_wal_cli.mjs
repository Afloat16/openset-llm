import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

const [sourceRoot, expectedRowsText] = process.argv.slice(2);
const expectedRows = Number(expectedRowsText);
assert.ok(sourceRoot && [1, 2].includes(expectedRows), "usage: probe source-root expected-restored-rows");
const dir = mkdtempSync(join(tmpdir(), "bili-cli-wal-probe-"));
const from = join(dir, "source's backup.db");
const source = new DatabaseSync(from);
try {
    source.exec("PRAGMA journal_mode=WAL; CREATE TABLE sessions (session_id TEXT PRIMARY KEY); INSERT INTO sessions VALUES ('checkpointed'); PRAGMA wal_checkpoint(TRUNCATE);");
    source.exec("INSERT INTO sessions VALUES ('committed-in-wal');");
    const sourceRows = source.prepare("SELECT session_id FROM sessions ORDER BY session_id").all();
    const mainBefore = readFileSync(from);
    const walBefore = readFileSync(`${from}-wal`);
    assert.ok(walBefore.length > 32);
    writeFileSync(join(dir, "index.db"), "corrupt target database");
    const cli = spawnSync(process.execPath, [resolve(sourceRoot, "dist/index.js"), "storage", "repair", "--from", from, "--json"], {
        encoding: "utf8",
        timeout: 30000,
        env: { ...process.env, BILI_SESSIONS_DIR: dir },
    });
    assert.equal(cli.error, undefined);
    assert.equal(cli.status, 0, cli.stderr || cli.stdout);
    const report = JSON.parse(cli.stdout);
    assert.equal(report.ok, true);
    assert.equal(report.sessionsRestored, 2);
    const restored = new DatabaseSync(join(dir, "index.db"), { readOnly: true });
    try {
        const restoredRows = restored.prepare("SELECT session_id FROM sessions ORDER BY session_id").all();
        console.log(JSON.stringify({ kind: "built-cli", expectedRestoredRows: expectedRows, sourceRows, walBytes: statSync(`${from}-wal`).size, report, restoredRows }, null, 2));
        assert.equal(restoredRows.length, expectedRows);
        if (expectedRows === 2) assert.deepEqual(restoredRows, sourceRows);
        else assert.deepEqual(restoredRows.map((row) => row.session_id), ["checkpointed"], "baseline must reproduce the specific missing committed WAL row");
    } finally {
        restored.close();
    }
    assert.deepEqual(readFileSync(from), mainBefore);
    assert.deepEqual(readFileSync(`${from}-wal`), walBefore);
} finally {
    source.close();
    rmSync(dir, { recursive: true, force: true });
}
