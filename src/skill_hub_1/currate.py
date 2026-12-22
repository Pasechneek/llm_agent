from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


def get_currency_rate():
    # Настройка опций Chrome
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Запуск Chrome в headless режиме
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")

    # Инициализация драйвера Chrome
    service = Service(executable_path='/path/to/chromedriver')  # Укажите путь к chromedriver
    driver = webdriver.Chrome(service=service, options=chrome_options)

    try:
        # Открытие страницы
        driver.get('https://yandex.ru/search/?text=курс+валют&lr=10998&clid=2574587&win=686&src=suggest_B')

        # Ждем, пока элемент с курсом валют загрузится
        rate_element = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CLASS_NAME, 'ConverterCard-Price'))
        )

        # Получаем курс валют
        rate = rate_element.text.strip()
        return rate
    finally:
        # Закрываем браузер
        driver.quit()

if __name__ == '__main__':
    rate = get_currency_rate()
    print(rate)