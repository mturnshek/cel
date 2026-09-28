import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Client } from './client.ts';

class FakeWorker {
  messages = [];
  terminated = false;
  postMessage(message) {
    this.messages.push(message);
  }
  terminate() {
    this.terminated = true;
  }
  respond(data) {
    this.onmessage({ data });
  }
}
test('request IDs route out-of-order replies and operation errors stay recoverable', async () => {
  const worker = new FakeWorker();
  const client = new Client(worker);
  const first = client.call('advance', { delta: 1 });
  const second = client.call('sync');
  worker.respond({ id: 2, result: { index: 2 } });
  worker.respond({ id: 1, result: { index: 1 } });
  assert.equal((await first).index, 1);
  assert.equal((await second).index, 2);
  const failed = assert.rejects(
    client.call('select', { preset: -1, parallel: true }),
    /Unknown preset/,
  );
  worker.respond({ id: 3, error: 'Unknown preset' });
  await failed;
  const next = client.call('sync');
  worker.respond({ id: 4, result: { index: 2 } });
  assert.equal((await next).index, 2);
  client.close();
});
for (const reason of ['close', 'error', 'messageerror']) {
  test(`${reason} rejects pending and future requests`, async () => {
    const worker = new FakeWorker();
    const client = new Client(worker);
    const pending = [client.call('sync'), client.call('rgb')].map((p) =>
      assert.rejects(p),
    );
    if (reason === 'close') client.close();
    else if (reason === 'error') worker.onerror({ message: 'Worker crashed' });
    else worker.onmessageerror();
    await Promise.all(pending);
    await assert.rejects(client.call('advance', { delta: 1 }));
    assert.equal(worker.messages.length, 2);
    assert.equal(worker.terminated, true);
    client.close();
  });
}
test('a failed postMessage cleans up that request without poisoning the client', async () => {
  const worker = new FakeWorker();
  const client = new Client(worker);
  worker.postMessage = () => {
    throw new Error('Not cloneable');
  };
  await assert.rejects(client.call('sync'), /Not cloneable/);
  assert.equal(client.pending.size, 0);
  worker.postMessage = FakeWorker.prototype.postMessage;
  const next = client.call('sync');
  worker.respond({ id: 2, result: { index: 0 } });
  assert.equal((await next).index, 0);
  client.close();
});
