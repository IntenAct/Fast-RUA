import {test, expect} from '@playwright/test';
test('automatic startup, services, saved settings and real three.js scene from recorded feedback', async ({
  page,
  context,
}, testInfo) => {
  test.setTimeout(50000);
  const errors: string[] = [];
  page.on('response', (res) => {
    if (res.status() >= 400) errors.push(res.status() + ' ' + res.url());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (e) => {
    if (e.type() === 'error') console.log(e.text());
  });
  await page.goto('/');
  const button = (name: string) => page.getByRole('button', {name, exact: true});
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible({timeout: 15000});
  await expect(page.locator('input[type=password]')).toHaveCount(0);
  await expect(button('使能双臂')).toBeDisabled();
  await expect(page.locator('.camera img')).toHaveCount(3);
  await expect(page.locator('.workspace [data-side=left]')).toHaveAttribute('style', /left:/, {timeout: 10000});
  const cameras = await page.locator('.camera').evaluateAll((items) => items.map((el) => el.getBoundingClientRect()));
  for (const rect of cameras) {
    expect(rect.top).toBe(cameras[0].top);
    expect(rect.width).toBeGreaterThan(420);
    expect(rect.height).toBeGreaterThan(315);
  }
  const viewer = await page.locator('.workspace .viewer').boundingBox();
  const arms = await page.locator('.arms').boundingBox();
  expect(arms!.x).toBeGreaterThan(viewer!.x + viewer!.width);
  expect(arms!.y).toBe(viewer!.y);
  await expect(page.locator('.joints > div')).toHaveCount(12);
  await page.screenshot({path: testInfo.outputPath('station.png'), fullPage: true});
  const other = await context.newPage();
  await other.goto('/');
  await expect(other.getByText(/确认没有其他控制页面/)).toBeVisible();
  await other.close();
  await expect(button('停止模型推理')).toBeDisabled();
  await expect(button('停止推理服务')).toHaveCount(0);
  await button('启动推理服务').click();
  await expect(page.getByText('Gateway · 运行中')).toBeVisible({timeout: 12000});
  await expect(button('停止推理服务')).toBeEnabled();
  await expect(button('启动推理服务')).toHaveCount(0);
  const model = page.getByLabel('模型选择', {exact: true});
  const config = async () => (await (await page.request.get('/api/config')).json()).config;
  await expect(model).toHaveValue('4B');
  await model.selectOption('9B');
  await expect(button('重启推理服务并应用配置')).toBeVisible();
  await expect.poll(config).toMatchObject({
    model: 'fast-rua-9b-sft',
    model_path: expect.stringMatching(/\/models\/Fast-RUA-9B-SFT$/),
    gpus: '0,1',
    gpu_memory: 0.74,
    gateway_port: 28844,
    sam3: false,
  });
  await model.selectOption('4B');
  await expect(button('重启推理服务并应用配置')).toHaveCount(0);
  await expect.poll(config).toMatchObject({
    model: 'fast-rua-4b-sft',
    model_path: expect.stringMatching(/\/models\/Fast-RUA-4B-SFT$/),
    gpus: '0',
    gpu_memory: 0.85,
  });
  await button('服务管理').click();
  await expect(button('停止推理服务')).toBeEnabled();
  await expect(button('启动推理服务')).toHaveCount(0);
  await button('工作台').click();
  await page.getByLabel('任务指令').fill('等待模型回复');
  await button('执行任务').click();
  await expect(page.locator('.dialog')).toHaveCount(0);
  const inference = async () => (await page.request.get('/test/inference')).json();
  await expect.poll(inference, {timeout: 10000}).toMatchObject({requests: 1});
  await expect(model).toBeDisabled();
  await expect(button('停止推理服务')).toBeDisabled();
  await button('停止模型推理').click();
  await expect.poll(inference).toMatchObject({disconnected: true});
  await expect(page.getByText('任务已人工停止')).toBeVisible();
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await expect(button('停止模型推理')).toBeDisabled();
  const next = await page.request.post('http://127.0.0.1:28844/v1/chat/completions', {data: {messages: []}});
  expect(next.status()).toBe(200);
  await button('停止推理服务').click();
  await expect(page.getByText('Gateway · 未启动')).toBeVisible();
  await expect(page.getByText('vLLM · 外部服务')).toBeVisible();
  await expect(button('停止推理服务')).toHaveCount(0);
  await expect(button('启动推理服务')).toBeEnabled();
  await button('停止运动').click();
  await expect(page.getByText(/停止请求已发送/)).toBeVisible();
  await button('释放控制').first().click();
  await button('确认释放控制').click();
  await expect(button('连接设备')).toBeEnabled();
  await page.reload();
  await expect(button('连接设备')).toBeEnabled();
  await button('连接设备').click();
  await expect(page.getByText('只读预览')).toBeVisible();
  await expect
    .poll(() =>
      page
        .locator('.camera img')
        .evaluateAll((images) => images.filter((i) => (i as HTMLImageElement).naturalWidth > 0).length),
    )
    .toBe(3);
  await button('使能双臂').click();
  await button('确认使能双臂').click();
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await expect(page.getByText(/回零会先打开双爪/)).toBeVisible();
  const home = button('直接回零');
  const response = page.waitForResponse('**/api/home', {timeout: 5000});
  await home.click();
  await expect(page.locator('.dialog')).toHaveCount(0);
  const sent = await response;
  expect(sent.ok()).toBe(true);
  expect(sent.request().postDataJSON()).toEqual({confirmed: true});
  await expect
    .poll(async () => {
      const {robot} = await (await page.request.get('/api/state')).json();
      return !!robot.plan && !robot.pending && !robot.error && robot.report?.confirmed;
    })
    .toBe(true);
  await expect(page.getByText('已使能 · 保持姿态')).toBeVisible();
  await expect(home).toBeEnabled();
  await page.setViewportSize({width: 390, height: 844});
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({path: testInfo.outputPath('mobile.png'), fullPage: true});
  await page.setViewportSize({width: 1440, height: 1000});
  await button('释放控制').first().click();
  await button('确认释放控制').click();
  await expect(button('连接设备')).toBeVisible();
  await button('服务管理').click();
  await expect(page.getByText('vLLM', {exact: true})).toBeVisible();
  await expect(button('启动推理服务')).toBeEnabled();
  await expect(button('停止推理服务')).toHaveCount(0);
  await button('系统设置').click();
  await page.getByLabel('最大步数').fill('123');
  await model.selectOption('9B');
  await expect(page.getByLabel('本地模型名称')).toHaveValue('fast-rua-9b-sft');
  await expect(page.getByLabel('vLLM GPU 编号')).toHaveValue('0,1');
  expect((await config()).model).toBe('fast-rua-4b-sft');
  await button('保存配置').click();
  await expect(page.getByText('配置已保存')).toBeVisible();
  await expect.poll(config).toMatchObject({model: 'fast-rua-9b-sft', steps: 123});
  await page.reload();
  await expect(model).toHaveValue('9B');
  await button('系统设置').click();
  await expect(page.getByLabel('最大步数')).toHaveValue('123');
  await button('历史记录').click();
  await page.getByText('轨迹检查').click();
  await expect(page.locator('canvas')).toBeVisible();
  await expect(page.locator('[data-side=left]')).toHaveAttribute('style', /left:/, {timeout: 10000});
  await button('播放').click();
  await expect(page.getByText('1.1 s', {exact: false})).toBeVisible();
  await page.screenshot({path: testInfo.outputPath('scene.png')});
  await page.setViewportSize({width: 390, height: 844});
  await button('工作台').click();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(errors).toEqual([]);
});
