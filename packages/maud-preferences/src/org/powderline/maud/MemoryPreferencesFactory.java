package org.powderline.maud;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.prefs.AbstractPreferences;
import java.util.prefs.BackingStoreException;
import java.util.prefs.Preferences;
import java.util.prefs.PreferencesFactory;

/**
 * A java.util.prefs store that lives only in the memory of one JVM.
 *
 * <p>PowderLine runs MAUD with
 * {@code -Djava.util.prefs.PreferencesFactory=org.powderline.maud.MemoryPreferencesFactory}
 * and this class on the class path. MAUD then reads and writes its preferences
 * here, never in the user's own store (the registry on Windows, ~/.java on
 * Linux, a plist on macOS), so a stored preference can never reach a run and a
 * run leaves nothing behind.
 *
 * <p>The store starts empty. If the system property
 * {@code powderline.maud.preferences} names a file, its settings are loaded
 * into the user root at first use: one setting per line, the node path, a TAB,
 * the key, a TAB, the value, in UTF-8. Blank lines are skipped. Any other line
 * that does not have exactly three fields, or a file that cannot be read, is
 * an error: it is printed to standard error and thrown, so the run stops
 * instead of going on without the settings.
 *
 * <p>This class implements the JDK's public java.util.prefs interfaces only;
 * it holds no MAUD code.
 */
public final class MemoryPreferencesFactory implements PreferencesFactory {
  /** The system property naming the settings file. */
  public static final String SETTINGS_PROPERTY = "powderline.maud.preferences";

  private static final Object LOCK = new Object();
  private static Preferences user;
  private static Preferences system;

  public Preferences userRoot() {
    synchronized (LOCK) {
      if (user == null) {
        Node root = new Node(null, "");
        String file = System.getProperty(SETTINGS_PROPERTY);
        if (file != null) {
          load(root, file);
        }
        user = root;
      }
      return user;
    }
  }

  public Preferences systemRoot() {
    synchronized (LOCK) {
      if (system == null) {
        system = new Node(null, "");
      }
      return system;
    }
  }

  private static void load(Preferences root, String file) {
    List<String> lines;
    try {
      lines = Files.readAllLines(Paths.get(file), StandardCharsets.UTF_8);
    } catch (IOException | RuntimeException e) {
      throw fail("cannot read " + file + ": " + e);
    }
    for (int i = 0; i < lines.size(); i++) {
      String line = lines.get(i);
      if (line.isEmpty()) {
        continue;
      }
      String[] f = line.split("\t", -1);
      if (f.length != 3) {
        throw fail(file + " line " + (i + 1) + ": expected node path, key and value separated by"
            + " two TABs, found " + f.length + " field(s)");
      }
      try {
        root.node(f[0]).put(f[1], f[2]);
      } catch (RuntimeException e) {
        throw fail(file + " line " + (i + 1) + ": " + e.getMessage());
      }
    }
  }

  private static IllegalStateException fail(String message) {
    String text = SETTINGS_PROPERTY + ": " + message;
    System.err.println(text);
    return new IllegalStateException(text);
  }

  static final class Node extends AbstractPreferences {
    private final Map<String, String> values = new HashMap<>();
    private final Map<String, Node> children = new HashMap<>();

    Node(Node parent, String name) {
      super(parent, name);
    }

    @Override
    protected void putSpi(String key, String value) {
      values.put(key, value);
    }

    @Override
    protected String getSpi(String key) {
      return values.get(key);
    }

    @Override
    protected void removeSpi(String key) {
      values.remove(key);
    }

    @Override
    protected void removeNodeSpi() throws BackingStoreException {
      values.clear();
      Preferences p = parent();
      if (p instanceof Node) {
        ((Node) p).children.remove(name());
      }
    }

    @Override
    protected String[] keysSpi() {
      return values.keySet().toArray(new String[0]);
    }

    @Override
    protected String[] childrenNamesSpi() {
      return children.keySet().toArray(new String[0]);
    }

    @Override
    protected AbstractPreferences childSpi(String name) {
      return children.computeIfAbsent(name, n -> new Node(this, n));
    }

    @Override
    protected void syncSpi() {
    }

    @Override
    protected void flushSpi() {
    }
  }
}
