import numpy as np
import matplotlib.pyplot as plt

# تعریف فرکانس‌ها (جلوگیری از تقسیم بر صفر دقیق روی 0 و 0.5)
w = np.linspace(0.001, 3.0, 1000)
# جابجا کردن نقاط بسیار نزدیک به 0.5 برای جلوگیری از خطا در محاسبات عددی
w[np.abs(w - 0.5) < 1e-4] = 0.5001

# محاسبه A(w)
term_a1 = (1 - np.cos(w * np.pi)) / (np.pi * w**2)
term_a2 = np.cos(w * np.pi) / (0.5 - 2 * w**2)
A = (1 / np.pi) * (term_a1 + term_a2)

# محاسبه B(w) اصلاح‌شده
term_b1 = -1 / w
term_b2 = np.sin(w * np.pi) / (np.pi * w**2)
term_b3 = (2 * np.sin(w * np.pi) - 4 * w) / (1 - 4 * w**2)
B = (1 / np.pi) * (term_b1 + term_b2 + term_b3)

# محاسبه دامنه پیوسته
C = np.sqrt(A**2 + B**2)

# رسم نمودار
plt.figure(figsize=(8, 5))
plt.plot(w, C, label=r'$|C(w)|$', color='blue', linewidth=2)
plt.title('Continuous Frequency Spectrum |C(w)|')
plt.xlabel('Frequency (w)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.xlim(0, 3)
plt.ylim(0, 1.3)
plt.legend()
plt.show()