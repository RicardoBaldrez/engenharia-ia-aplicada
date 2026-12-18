import { test, expect, type Page } from '@playwright/test';

const initialTitles = ['AI Alien', 'Predator Night Vision', 'ET Bilu'];
const newImage = {
  title: 'My new image',
  url: 'https://erickwendel.github.io/vanilla-js-web-app-example/img/ai-alien.jpeg',
};

const titleInput = (page: Page) => page.getByRole('textbox', { name: 'Image Title' });
const urlInput = (page: Page) => page.getByRole('textbox', { name: 'Image URL' });
const submitButton = (page: Page) => page.getByRole('button', { name: 'Submit Form' });
const cardTitles = (page: Page) => page.getByRole('article').getByRole('heading', { level: 4 });
const titleError = (page: Page) => page.getByText('Please type a title for the image.');
const urlError = (page: Page) => page.getByText('Please type a valid URL');

// each test runs in a new browser context, so localStorage always starts empty
test.beforeEach(async ({ page }) => {
  await page.goto('/vanilla-js-web-app-example/');
});

test.describe('form submission', () => {
  test.beforeEach(async ({ page }) => {
    await titleInput(page).fill(newImage.title);
    await urlInput(page).fill(newImage.url);
    await submitButton(page).click();
  });

  test('adds the new card to the end of the list and resets the form', async ({ page }) => {
    await expect(cardTitles(page)).toHaveText([...initialTitles, newImage.title]);
    await expect(page.getByRole('img', { name: `Image of an ${newImage.title}` })).toHaveAttribute('src', newImage.url);

    await expect(titleInput(page)).toBeEmpty();
    await expect(titleInput(page)).toBeFocused();
    await expect(urlInput(page)).toBeEmpty();
    await expect(titleError(page)).toBeHidden();
    await expect(urlError(page)).toBeHidden();
  });

  test('keeps the new card after reloading the page', async ({ page }) => {
    // the card is only rendered after it is saved, so wait for it before reloading
    await expect(cardTitles(page)).toHaveText([...initialTitles, newImage.title]);

    await page.reload();

    await expect(cardTitles(page)).toHaveText([...initialTitles, newImage.title]);
  });
});

test.describe('form validation', () => {
  test.afterEach(async ({ page }) => {
    await expect(cardTitles(page)).toHaveText(initialTitles);
  });

  test('requires both fields and focuses the first invalid one', async ({ page }) => {
    await submitButton(page).click();

    await expect(titleError(page)).toBeVisible();
    await expect(urlError(page)).toBeVisible();
    await expect(titleInput(page)).toBeFocused();
  });

  test('requires the title', async ({ page }) => {
    await urlInput(page).fill(newImage.url);
    await submitButton(page).click();

    await expect(titleError(page)).toBeVisible();
    await expect(urlError(page)).toBeHidden();
    await expect(titleInput(page)).toBeFocused();
  });

  test('requires the URL', async ({ page }) => {
    await titleInput(page).fill(newImage.title);
    await submitButton(page).click();

    await expect(titleError(page)).toBeHidden();
    await expect(urlError(page)).toBeVisible();
    await expect(urlInput(page)).toBeFocused();
  });

  test('rejects an invalid URL', async ({ page }) => {
    await titleInput(page).fill(newImage.title);
    await urlInput(page).fill('not-a-url');
    await submitButton(page).click();

    await expect(titleError(page)).toBeHidden();
    await expect(urlError(page)).toBeVisible();
    await expect(urlInput(page)).toBeFocused();
    await expect(urlInput(page)).toHaveValue('not-a-url');
  });
});
