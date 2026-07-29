//! The manager's window: a list of machines, and what each is made of.
//!
//! # Why it is drawn out of text rather than built from widgets
//!
//! This crate already rasterises a font and puts a scaled texture on the
//! screen sixty times a second, because that is how the guest's console is
//! drawn. A manager is eight rows of labels and a highlight. Pulling in a
//! widget toolkit to get those would be a far larger dependency than the
//! thing it draws, and a second event loop to go with it.
//!
//! So the manager is a grid of characters, drawn by the same code as
//! everything else here. Every field of a machine is on screen at once, which
//! means there is nothing to discover and no state to be in — the list *is*
//! the interface.

/// One line of the manager's screen, and how it should look.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub text: String,
    /// Drawn as the current line.
    pub selected: bool,
    /// A heading rather than a machine: drawn dim, never selected.
    pub heading: bool,
}

impl Row {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            selected: false,
            heading: false,
        }
    }

    pub fn heading(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            selected: false,
            heading: true,
        }
    }
}

/// What the manager is doing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mode {
    /// Choosing a machine.
    #[default]
    Browsing,
    /// Editing the selected machine's fields.
    Editing,
}

/// Which field of a machine is being edited.
///
/// An explicit list rather than an index into something, because the editor
/// has to know what a field *means* to change it sensibly — memory goes up in
/// powers of two, an engine cycles through three named choices, and a path is
/// typed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field {
    Name,
    Engine,
    Memory,
    BootImage,
    Network,
    Display,
}

impl Field {
    pub const ALL: [Field; 6] = [
        Field::Name,
        Field::Engine,
        Field::Memory,
        Field::BootImage,
        Field::Network,
        Field::Display,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Field::Name => "name",
            Field::Engine => "engine",
            Field::Memory => "memory",
            Field::BootImage => "boot image",
            Field::Network => "network",
            Field::Display => "display",
        }
    }
}

/// What the manager wants the caller to do, once it has handled a key.
///
/// Returned rather than done, because this crate has no business launching
/// processes or writing files — it draws and it interprets keys. The same
/// split as the rest of the frontend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    None,
    /// Start the selected machine.
    Launch,
    /// Write the selected machine back to disk.
    Save,
    /// Make a new machine.
    Create,
    /// Delete the selected machine.
    Delete,
    /// Close the manager.
    Quit,
}

/// The manager's state: which machine, which field, and which mode.
///
/// Deliberately holds no machines of its own. It says *what* is selected and
/// the caller resolves that against its own library, so there is one copy of
/// the truth and the window cannot drift from it.
#[derive(Debug, Default)]
pub struct Manager {
    pub selected: usize,
    pub field: usize,
    pub mode: Mode,
    /// The text being typed into a field, if any.
    pub buffer: String,
    pub status: String,
}

impl Manager {
    pub fn new() -> Self {
        Self {
            status: "up/down: choose   enter: start   e: edit   n: new   q: quit".into(),
            ..Default::default()
        }
    }

    pub fn current_field(&self) -> Field {
        Field::ALL[self.field.min(Field::ALL.len() - 1)]
    }

    /// Handle one key. `count` is how many machines the caller has.
    ///
    /// Movement wraps, because a list that stops at the end makes the last
    /// item harder to reach than the others for no reason.
    pub fn key(&mut self, key: Key, count: usize) -> Action {
        match self.mode {
            Mode::Browsing => self.browse_key(key, count),
            Mode::Editing => self.edit_key(key),
        }
    }

    fn browse_key(&mut self, key: Key, count: usize) -> Action {
        match key {
            Key::Up if count > 0 => {
                self.selected = (self.selected + count - 1) % count;
                Action::None
            }
            Key::Down if count > 0 => {
                self.selected = (self.selected + 1) % count;
                Action::None
            }
            Key::Enter if count > 0 => Action::Launch,
            Key::Char('e') if count > 0 => {
                self.mode = Mode::Editing;
                self.field = 0;
                self.buffer.clear();
                self.status = "up/down: field   left/right: change   type: set   esc: done".into();
                Action::None
            }
            Key::Char('n') => Action::Create,
            Key::Char('d') if count > 0 => Action::Delete,
            Key::Char('q') | Key::Escape => Action::Quit,
            _ => Action::None,
        }
    }

    fn edit_key(&mut self, key: Key) -> Action {
        match key {
            Key::Escape | Key::Enter => {
                self.mode = Mode::Browsing;
                self.buffer.clear();
                self.status = "up/down: choose   enter: start   e: edit   n: new   q: quit".into();
                // Leaving the editor is the moment to write, so a machine is
                // never left changed on screen and unchanged on disk.
                Action::Save
            }
            Key::Up => {
                self.field = (self.field + Field::ALL.len() - 1) % Field::ALL.len();
                self.buffer.clear();
                Action::None
            }
            Key::Down => {
                self.field = (self.field + 1) % Field::ALL.len();
                self.buffer.clear();
                Action::None
            }
            // Left and right adjust; the caller applies them, because what
            // "next" means depends on the field — memory doubles, an engine
            // cycles, a flag toggles.
            Key::Left | Key::Right | Key::Char(_) | Key::Backspace => Action::None,
        }
    }

    /// Compose the screen from a library.
    ///
    /// Takes the descriptions rather than the machines so this crate stays
    /// ignorant of what a machine is — it lays out text.
    pub fn screen(&self, machines: &[MachineSummary]) -> Vec<Row> {
        let mut rows = vec![Row::heading("beemu machines"), Row::plain("")];
        if machines.is_empty() {
            rows.push(Row::plain("  no machines yet — press n to make one"));
        }
        for (i, m) in machines.iter().enumerate() {
            let mark = if m.running { "*" } else { " " };
            // Clipped to the screen rather than allowed to run off it: a line
            // that overflows is silently truncated by the renderer, and where
            // it lands is then decided by whichever field happened to be long.
            let mut text = format!("{mark} {:<14} {}", m.name, m.detail);
            text.truncate(78);
            rows.push(Row {
                text,
                selected: i == self.selected && self.mode == Mode::Browsing,
                heading: false,
            });
        }
        if self.mode == Mode::Editing {
            if let Some(m) = machines.get(self.selected) {
                rows.push(Row::plain(""));
                rows.push(Row::heading(format!("editing {}", m.name)));
                for (i, f) in Field::ALL.iter().enumerate() {
                    let value = m.fields.get(i).map(String::as_str).unwrap_or("");
                    let shown = if i == self.field && !self.buffer.is_empty() {
                        &self.buffer
                    } else {
                        value
                    };
                    rows.push(Row {
                        text: format!("   {:<12} {shown}", f.label()),
                        selected: i == self.field,
                        heading: false,
                    });
                }
            }
        }
        rows.push(Row::plain(""));
        rows.push(Row::heading(self.status.clone()));
        rows
    }
}

/// A machine as the manager needs to draw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineSummary {
    pub name: String,
    /// The one-line description shown beside the name.
    pub detail: String,
    /// Whether it is running right now.
    pub running: bool,
    /// Field values, in [`Field::ALL`] order.
    pub fields: Vec<String>,
}

/// The keys the manager understands, named rather than passed through as SDL
/// scancodes so this can be tested without a window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
    Backspace,
    Char(char),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn library(n: usize) -> Vec<MachineSummary> {
        (0..n)
            .map(|i| MachineSummary {
                name: format!("vm{i}"),
                detail: "2048 MiB, jit".into(),
                running: false,
                fields: vec![
                    format!("vm{i}"),
                    "jit".into(),
                    "2048".into(),
                    "".into(),
                    "beemu0".into(),
                    "yes".into(),
                ],
            })
            .collect()
    }

    /// Movement wraps: a list that stops at the end makes the last item
    /// harder to reach than the others for no reason.
    #[test]
    fn selection_wraps_both_ways() {
        let mut m = Manager::new();
        m.key(Key::Up, 3);
        assert_eq!(m.selected, 2, "up from the first goes to the last");
        m.key(Key::Down, 3);
        assert_eq!(m.selected, 0, "and back round");
    }

    /// An empty library must not move a selection that does not exist, nor
    /// offer to launch one.
    #[test]
    fn an_empty_library_is_safe() {
        let mut m = Manager::new();
        assert_eq!(m.key(Key::Down, 0), Action::None);
        assert_eq!(m.key(Key::Enter, 0), Action::None, "nothing to launch");
        assert_eq!(m.selected, 0);
        // But a new machine can always be made, which is the way out of empty.
        assert_eq!(m.key(Key::Char('n'), 0), Action::Create);
    }

    /// Enter launches what is selected.
    #[test]
    fn enter_launches() {
        let mut m = Manager::new();
        assert_eq!(m.key(Key::Enter, 2), Action::Launch);
    }

    /// Leaving the editor saves, so a machine is never left changed on screen
    /// and unchanged on disk.
    #[test]
    fn leaving_the_editor_saves() {
        let mut m = Manager::new();
        m.key(Key::Char('e'), 1);
        assert_eq!(m.mode, Mode::Editing);
        assert_eq!(m.key(Key::Escape, 1), Action::Save);
        assert_eq!(m.mode, Mode::Browsing);
    }

    /// In the editor, up and down move between fields rather than machines —
    /// the same keys meaning different things is the whole point of a mode.
    #[test]
    fn editing_moves_between_fields_not_machines() {
        let mut m = Manager::new();
        m.key(Key::Char('e'), 3);
        m.key(Key::Down, 3);
        assert_eq!(m.current_field(), Field::Engine);
        assert_eq!(m.selected, 0, "the machine did not change");
        m.key(Key::Up, 3);
        m.key(Key::Up, 3);
        assert_eq!(m.current_field(), Field::Display, "and wraps");
    }

    /// The screen shows every machine, marks the selected one, and never
    /// marks two.
    #[test]
    fn the_screen_marks_exactly_one_machine() {
        let mut m = Manager::new();
        m.selected = 1;
        let rows = m.screen(&library(3));
        let marked: Vec<_> = rows.iter().filter(|r| r.selected).collect();
        assert_eq!(marked.len(), 1);
        assert!(marked[0].text.contains("vm1"), "{:?}", marked[0].text);
    }

    /// Editing shows every field of the machine at once — there is nothing
    /// hidden because the list is the interface.
    #[test]
    fn editing_shows_every_field() {
        let mut m = Manager::new();
        m.key(Key::Char('e'), 1);
        let rows = m.screen(&library(1));
        for f in Field::ALL {
            assert!(
                rows.iter().any(|r| r.text.contains(f.label())),
                "{} is missing",
                f.label()
            );
        }
    }

    /// An empty library says so rather than showing a blank screen with no
    /// explanation of how to leave it.
    #[test]
    fn an_empty_library_explains_itself() {
        let m = Manager::new();
        let rows = m.screen(&[]);
        assert!(rows.iter().any(|r| r.text.contains("no machines yet")));
        assert!(rows.iter().any(|r| r.text.contains("n to make one")));
    }

    /// A running machine is marked, because the first question anyone asks a
    /// manager is which of these is up.
    #[test]
    fn running_machines_are_marked() {
        let mut lib = library(2);
        lib[1].running = true;
        let rows = Manager::new().screen(&lib);
        let running = rows.iter().find(|r| r.text.contains("vm1")).unwrap();
        assert!(running.text.starts_with('*'), "{:?}", running.text);
        let stopped = rows.iter().find(|r| r.text.contains("vm0")).unwrap();
        assert!(!stopped.text.starts_with('*'));
    }

    /// Quit is reachable from browsing by either key someone would try.
    #[test]
    fn quit_is_reachable() {
        let mut m = Manager::new();
        assert_eq!(m.key(Key::Char('q'), 1), Action::Quit);
        assert_eq!(m.key(Key::Escape, 1), Action::Quit);
    }
}
