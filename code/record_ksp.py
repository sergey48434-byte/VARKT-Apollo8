"""Запись телеметрии KSP через kRPC. Для остановки нажмите Ctrl+C."""
import csv
import time
from pathlib import Path

# Один файл на полёт. Нужные для модели величины записываем в СИ.
columns = ["met_s", "body", "altitude_m", "speed_m_s", "mass_kg", "stage",
           "thrust_N", "isp_s", "x", "y", "z", "vx", "vy", "vz",
           "dir_x", "dir_y", "dir_z"]

def record(game, file):
    ship = game.active_vessel
    writer = csv.writer(file, delimiter=";")
    writer.writerow(columns)
    last_ut = None
    while True:
        # Время UT нужно только для пропуска пауз. В файл идёт время миссии MET.
        ut = game.ut
        if ut != last_ut:
            body = ship.orbit.body
            frame = body.non_rotating_reference_frame
            flight = ship.flight(frame)
            row = [
                ship.met, body.name, flight.mean_altitude, flight.speed, ship.mass,
                ship.control.current_stage, ship.thrust, ship.specific_impulse,
                *ship.position(frame),   # x, y, z в метрах
                *ship.velocity(frame),   # vx, vy, vz в м/с
                *ship.direction(frame)   # направление оси корабля
            ]
            # Не смешиваем координаты относительно Кербина и Муны в одной строке.
            if body == ship.orbit.body:
                writer.writerow(row)
                file.flush()
                last_ut = ut
        time.sleep(0.5)

if __name__ == "__main__":
    import krpc
    path = Path(__file__).resolve().parents[1] / "data" / (time.strftime("flight_%Y%m%d_%H%M%S.csv"))
    conn = krpc.connect(name="VARKT")
    try:
        with path.open("x", encoding="utf-8-sig", newline="") as file:
            print("Запись в", path, "| Остановка: Ctrl+C")
            record(conn.space_center, file)
    except KeyboardInterrupt:
        print("Запись завершена.")
    finally:
        conn.close()
