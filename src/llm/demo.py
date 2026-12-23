import requests
from bs4 import BeautifulSoup

"""Возвращает актуальный курс валюты. Рубль к доллару."""
def get_currency_rate():
    # Настройка опций Chrome
    chrome_options = Options()
    chrome_options.add_argument("--headless")  # Запуск Chrome в headless режиме
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")

    # Отправляем GET-запрос на страницу с курсом валют
    url = 'https://yandex.ru/search/?text=курс+валют&lr=10998&clid=2574587&win=686&src=suggest_B'
    response = requests.get(url)
    
    # Проверяем, успешен ли запрос
    if response.status_code == 200:
        # Парсим HTML-контент страницы
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Ищем элемент с курсом валюты
        rate_element = soup.find('div', class_='ConverterCard-Price')
        
        # Получаем курс валюты
        if rate_element:
            rate = rate_element.text.strip()
            return rate
        else:
            return 'Элемент с курсом валюты не найден'
    else:
        return 'Ошибка при получении данных'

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